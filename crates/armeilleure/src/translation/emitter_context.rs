// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Base IR builder context.
//!
//! `EmitterContext` holds the arena storage for operands, operations,
//! and basic blocks, and provides typed builder methods that map 1:1
//! to IR instructions. This mirrors the C#
//! `ARMeilleure.Translation.EmitterContext` class.

use crate::intermediate_repr::{
    AtomicRmwOp, BasicBlock, BasicBlockFrequency, BasicBlockId, Comparison, Instruction, Intrinsic,
    OperandData, OperandId, OperandType, OperationData, OperationId, Symbol, operand_factory,
    operation_factory,
};
use crate::translation::ControlFlowGraph;

// ---------------------------------------------------------------------------
// Arena storage for the translation unit
// ---------------------------------------------------------------------------

/// Arena-based IR builder.
///
/// Stores the full set of operands, operations, and basic blocks for a
/// single translation unit.  Builder methods append to the current basic
/// block and return lightweight [`OperandId`] handles.
pub struct EmitterContext {
    // Arenas.
    operands: Vec<OperandData>,
    operations: Vec<OperationData>,
    blocks: Vec<BasicBlock>,

    // Block list (intrusive doubly-linked list via indices).
    blocks_first: BasicBlockId,
    blocks_last: BasicBlockId,
    blocks_count: usize,

    // Current state.
    current_block: BasicBlockId,
    if_block: BasicBlockId,
    locals_count: i32,
    needs_new_block: bool,
    next_block_freq: BasicBlockFrequency,

    // Label -> block mapping.
    labels: Vec<(OperandId, BasicBlockId)>,

    // Optional override for the CFG entry block. When `None` the entry is the
    // first block emitted; a multi-block function whose entry address is not the
    // lowest-address block (a backward branch) sets this so the entry is the
    // block at the entry address, not the lowest-address one.
    entry_override: Option<BasicBlockId>,
}

impl EmitterContext {
    /// Create a new empty emitter context.
    #[must_use]
    pub fn new() -> Self {
        Self {
            operands: Vec::with_capacity(256),
            operations: Vec::with_capacity(256),
            blocks: Vec::with_capacity(16),
            blocks_first: BasicBlockId::NONE,
            blocks_last: BasicBlockId::NONE,
            blocks_count: 0,
            current_block: BasicBlockId::NONE,
            if_block: BasicBlockId::NONE,
            locals_count: 0,
            needs_new_block: true,
            next_block_freq: BasicBlockFrequency::Default,
            labels: Vec::new(),
            entry_override: None,
        }
    }

    // -----------------------------------------------------------------------
    // Arena accessors
    // -----------------------------------------------------------------------

    /// Get a reference to an operand by ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    #[must_use]
    pub fn operand(&self, id: OperandId) -> &OperandData {
        &self.operands[id.index() as usize]
    }

    /// Get a mutable reference to an operand by ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    pub fn operand_mut(&mut self, id: OperandId) -> &mut OperandData {
        &mut self.operands[id.index() as usize]
    }

    /// Get a reference to an operation by ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    #[must_use]
    pub fn operation(&self, id: OperationId) -> &OperationData {
        &self.operations[id.index() as usize]
    }

    /// Get a mutable reference to an operation by ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    pub fn operation_mut(&mut self, id: OperationId) -> &mut OperationData {
        &mut self.operations[id.index() as usize]
    }

    /// Get a reference to a basic block by ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    #[must_use]
    pub fn block(&self, id: BasicBlockId) -> &BasicBlock {
        &self.blocks[id.index() as usize]
    }

    /// Get a mutable reference to a basic block by ID.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range.
    pub fn block_mut(&mut self, id: BasicBlockId) -> &mut BasicBlock {
        &mut self.blocks[id.index() as usize]
    }

    /// Total number of operands allocated.
    #[must_use]
    pub fn operand_count(&self) -> usize {
        self.operands.len()
    }

    /// Total number of operations allocated.
    #[must_use]
    pub fn operation_count(&self) -> usize {
        self.operations.len()
    }

    /// Total number of blocks.
    #[must_use]
    pub const fn block_count(&self) -> usize {
        self.blocks_count
    }

    /// Number of local variables allocated.
    #[must_use]
    pub const fn locals_count(&self) -> i32 {
        self.locals_count
    }

    /// ID of the first block in the block list.
    #[must_use]
    pub const fn first_block(&self) -> BasicBlockId {
        self.blocks_first
    }

    /// `true` if the current block ends with a `Return`/`Tailcall`/`GuestReturn`
    /// -- i.e. the translated function already hands control back to its caller. The
    /// translator uses this to decide whether to append a dispatcher-return for
    /// a block that merely falls through (e.g. after an `SVC`).
    #[must_use]
    pub fn current_block_returns(&self) -> bool {
        !self.current_block.is_none() && self.ends_with_unconditional(self.current_block)
    }

    /// Consume the emitter and produce the [`ControlFlowGraph`] for the IR built
    /// so far. The first block is the entry. Mirrors C#
    /// `EmitterContext.GetControlFlowGraph`.
    ///
    /// # Panics
    ///
    /// Panics if no block was ever emitted (nothing to compile).
    #[must_use]
    pub fn into_control_flow_graph(self) -> ControlFlowGraph {
        assert!(
            !self.blocks_first.is_none(),
            "into_control_flow_graph: emitter produced no blocks"
        );
        let entry = self.entry_override.unwrap_or(self.blocks_first);
        ControlFlowGraph::new(
            self.operands,
            self.operations,
            self.blocks,
            entry,
            self.blocks_first,
            self.blocks_last,
            self.blocks_count,
            self.locals_count,
        )
    }

    // -----------------------------------------------------------------------
    // Internal arena helpers
    // -----------------------------------------------------------------------

    /// Allocate an operand in the arena and return its ID.
    #[allow(clippy::cast_possible_truncation)]
    fn alloc_operand(&mut self, data: OperandData) -> OperandId {
        let id = OperandId::new(self.operands.len() as u32);
        self.operands.push(data);
        id
    }

    /// Allocate an operation in the arena and return its ID.
    #[allow(clippy::cast_possible_truncation)]
    fn alloc_operation(&mut self, data: OperationData) -> OperationId {
        let id = OperationId::new(self.operations.len() as u32);
        self.operations.push(data);
        id
    }

    /// Allocate a basic block in the arena and return its ID.
    #[allow(clippy::cast_possible_truncation)]
    fn alloc_block(&mut self, block: BasicBlock) -> BasicBlockId {
        let id = BasicBlockId::new(self.blocks.len() as u32);
        self.blocks.push(block);
        id
    }

    // -----------------------------------------------------------------------
    // Operand constructors (mirror Operand.Factory)
    // -----------------------------------------------------------------------

    /// Create a typed constant operand.
    pub fn const_typed(&mut self, ty: OperandType, value: i64) -> OperandId {
        self.alloc_operand(operand_factory::typed_const(ty, value))
    }

    /// Create a 32-bit integer constant.
    pub fn const_i32(&mut self, value: i32) -> OperandId {
        self.alloc_operand(operand_factory::const_i32(value))
    }

    /// Create a 64-bit integer constant.
    pub fn const_i64(&mut self, value: i64) -> OperandId {
        self.alloc_operand(operand_factory::const_i64(value))
    }

    /// Create a 64-bit constant with a relocation symbol.
    pub fn const_i64_symbol(&mut self, value: i64, symbol: Symbol) -> OperandId {
        self.alloc_operand(operand_factory::const_i64_symbol(value, symbol))
    }

    /// Create a single-precision floating-point constant.
    pub fn const_f32(&mut self, value: f32) -> OperandId {
        self.alloc_operand(operand_factory::const_f32(value))
    }

    /// Create a double-precision floating-point constant.
    pub fn const_f64(&mut self, value: f64) -> OperandId {
        self.alloc_operand(operand_factory::const_f64(value))
    }

    /// Create a local variable operand.
    fn local(&mut self, ty: OperandType) -> OperandId {
        self.alloc_operand(operand_factory::local(ty))
    }

    /// Create a label operand.
    pub fn label(&mut self) -> OperandId {
        self.alloc_operand(operand_factory::label())
    }

    /// Create a register operand.
    pub fn register(
        &mut self,
        index: i32,
        reg_type: crate::intermediate_repr::RegisterType,
        ty: OperandType,
    ) -> OperandId {
        self.alloc_operand(operand_factory::register(index, reg_type, ty))
    }

    /// Allocate a numbered local variable.
    pub fn allocate_local(&mut self, ty: OperandType) -> OperandId {
        let local = self.local(ty);
        self.locals_count += 1;
        let num = self.locals_count;
        self.operand_mut(local).number_local(num);
        local
    }

    // -----------------------------------------------------------------------
    // Core IR builder: append operation to current block
    // -----------------------------------------------------------------------

    /// Append an operation with no sources.
    fn emit0(&mut self, inst: Instruction, dest: OperandId) -> OperandId {
        self.new_next_block_if_needed();
        let op_data = operation_factory::operation_0(inst, dest);
        let op_id = self.alloc_operation(op_data);
        self.append_to_current_block(op_id);
        dest
    }

    /// Append an operation with 1 source.
    fn emit1(&mut self, inst: Instruction, dest: OperandId, s0: OperandId) -> OperandId {
        self.new_next_block_if_needed();
        let op_data = operation_factory::operation_1(inst, dest, s0);
        let op_id = self.alloc_operation(op_data);
        self.append_to_current_block(op_id);
        dest
    }

    /// Append an operation with 2 sources.
    fn emit2(
        &mut self,
        inst: Instruction,
        dest: OperandId,
        s0: OperandId,
        s1: OperandId,
    ) -> OperandId {
        self.new_next_block_if_needed();
        let op_data = operation_factory::operation_2(inst, dest, s0, s1);
        let op_id = self.alloc_operation(op_data);
        self.append_to_current_block(op_id);
        dest
    }

    /// Append an operation with 3 sources.
    fn emit3(
        &mut self,
        inst: Instruction,
        dest: OperandId,
        s0: OperandId,
        s1: OperandId,
        s2: OperandId,
    ) -> OperandId {
        self.new_next_block_if_needed();
        let op_data = operation_factory::operation_3(inst, dest, s0, s1, s2);
        let op_id = self.alloc_operation(op_data);
        self.append_to_current_block(op_id);
        dest
    }

    /// Append an operation with N sources.
    fn emit_n(&mut self, inst: Instruction, dest: OperandId, sources: &[OperandId]) -> OperandId {
        self.new_next_block_if_needed();
        let op_data = operation_factory::operation_n(inst, dest, sources);
        let op_id = self.alloc_operation(op_data);
        self.append_to_current_block(op_id);
        dest
    }

    /// Append an intrinsic operation with N sources.
    fn emit_intrinsic(
        &mut self,
        intrin: Intrinsic,
        dest: OperandId,
        sources: &[OperandId],
    ) -> OperandId {
        self.new_next_block_if_needed();
        let op_data = operation_factory::intrinsic_op(intrin, dest, sources);
        let op_id = self.alloc_operation(op_data);
        self.append_to_current_block(op_id);
        dest
    }

    /// Link operation into the current block's operation list.
    fn append_to_current_block(&mut self, op_id: OperationId) {
        let block_id = self.current_block;
        debug_assert!(
            !block_id.is_none(),
            "no current block to append operation to"
        );

        let block = &mut self.blocks[block_id.index() as usize];
        let last = block.operations_last;

        if last.is_none() {
            block.operations_first = op_id;
        } else {
            self.operations[last.index() as usize].list_next = op_id;
            self.operations[op_id.index() as usize].list_prev = last;
        }
        self.blocks[block_id.index() as usize].operations_last = op_id;
        self.blocks[block_id.index() as usize].operations_count += 1;
    }

    // -----------------------------------------------------------------------
    // Arithmetic operations
    // -----------------------------------------------------------------------

    /// IR add: `dest = op1 + op2`.
    pub fn add(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::Add, dest, op1, op2)
    }

    /// IR subtract: `dest = op1 - op2`.
    pub fn subtract(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::Subtract, dest, op1, op2)
    }

    /// IR multiply: `dest = op1 * op2`.
    pub fn multiply(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::Multiply, dest, op1, op2)
    }

    /// IR signed division: `dest = op1 / op2`.
    pub fn divide(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::Divide, dest, op1, op2)
    }

    /// IR unsigned division: `dest = op1 / op2` (unsigned).
    pub fn divide_ui(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::DivideUI, dest, op1, op2)
    }

    /// IR negate: `dest = -op1`.
    pub fn negate(&mut self, op1: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit1(Instruction::Negate, dest, op1)
    }

    /// IR signed 64-bit multiply high: `dest = (op1 * op2) >> 64` (signed).
    pub fn multiply64_high_si(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let dest = self.local(OperandType::I64);
        self.emit2(Instruction::Multiply64HighSI, dest, op1, op2)
    }

    /// IR unsigned 64-bit multiply high: `dest = (op1 * op2) >> 64` (unsigned).
    pub fn multiply64_high_ui(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let dest = self.local(OperandType::I64);
        self.emit2(Instruction::Multiply64HighUI, dest, op1, op2)
    }

    // -----------------------------------------------------------------------
    // Bitwise operations
    // -----------------------------------------------------------------------

    /// IR bitwise AND.
    pub fn bitwise_and(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::BitwiseAnd, dest, op1, op2)
    }

    /// IR bitwise OR.
    pub fn bitwise_or(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::BitwiseOr, dest, op1, op2)
    }

    /// IR bitwise XOR.
    pub fn bitwise_exclusive_or(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::BitwiseExclusiveOr, dest, op1, op2)
    }

    /// IR bitwise NOT.
    pub fn bitwise_not(&mut self, op1: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit1(Instruction::BitwiseNot, dest, op1)
    }

    // -----------------------------------------------------------------------
    // Shift / rotate operations
    // -----------------------------------------------------------------------

    /// IR shift left.
    pub fn shift_left(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::ShiftLeft, dest, op1, op2)
    }

    /// IR arithmetic shift right (signed).
    pub fn shift_right_si(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::ShiftRightSI, dest, op1, op2)
    }

    /// IR logical shift right (unsigned).
    pub fn shift_right_ui(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::ShiftRightUI, dest, op1, op2)
    }

    /// IR rotate right.
    pub fn rotate_right(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit2(Instruction::RotateRight, dest, op1, op2)
    }

    // -----------------------------------------------------------------------
    // Comparison operations
    // -----------------------------------------------------------------------

    /// IR integer compare.
    pub fn i_compare(&mut self, op1: OperandId, op2: OperandId, comp: Comparison) -> OperandId {
        let comp_const = self.const_i32(comp as i32);
        let dest = self.local(OperandType::I32);
        self.emit3(Instruction::Compare, dest, op1, op2, comp_const)
    }

    /// `op1 == op2`.
    pub fn i_compare_equal(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::Equal)
    }

    /// `op1 != op2`.
    pub fn i_compare_not_equal(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::NotEqual)
    }

    /// `op1 > op2` (signed).
    pub fn i_compare_greater(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::Greater)
    }

    /// `op1 >= op2` (signed).
    pub fn i_compare_greater_or_equal(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::GreaterOrEqual)
    }

    /// `op1 > op2` (unsigned).
    pub fn i_compare_greater_ui(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::GreaterUi)
    }

    /// `op1 >= op2` (unsigned).
    pub fn i_compare_greater_or_equal_ui(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::GreaterOrEqualUi)
    }

    /// `op1 < op2` (signed).
    pub fn i_compare_less(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::Less)
    }

    /// `op1 <= op2` (signed).
    pub fn i_compare_less_or_equal(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::LessOrEqual)
    }

    /// `op1 < op2` (unsigned).
    pub fn i_compare_less_ui(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::LessUi)
    }

    /// `op1 <= op2` (unsigned).
    pub fn i_compare_less_or_equal_ui(&mut self, op1: OperandId, op2: OperandId) -> OperandId {
        self.i_compare(op1, op2, Comparison::LessOrEqualUi)
    }

    // -----------------------------------------------------------------------
    // Byte swap / count leading zeros
    // -----------------------------------------------------------------------

    /// IR byte swap.
    pub fn byte_swap(&mut self, op1: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit1(Instruction::ByteSwap, dest, op1)
    }

    /// Count leading zeros.
    pub fn count_leading_zeros(&mut self, op1: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit1(Instruction::CountLeadingZeros, dest, op1)
    }

    // -----------------------------------------------------------------------
    // Conversion operations
    // -----------------------------------------------------------------------

    /// Truncate I64 to I32.
    pub fn convert_i64_to_i32(&mut self, op1: OperandId) -> OperandId {
        let dest = self.local(OperandType::I32);
        self.emit1(Instruction::ConvertI64ToI32, dest, op1)
    }

    /// Convert integer to floating-point (signed).
    pub fn convert_to_fp(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::ConvertToFP, dest, op1)
    }

    /// Convert unsigned integer to floating point.
    pub fn convert_to_fp_ui(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::ConvertToFPUI, dest, op1)
    }

    /// Convert floating point to a signed integer of type `ty`, saturating
    /// (truncates toward zero; NaN -> 0; out-of-range -> clamped) -- the `AArch64`
    /// `FCVTZS` result, applied after any explicit rounding.
    pub fn convert_to_sint_sat(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::ConvertToSIntSat, dest, op1)
    }

    /// Convert floating point to an unsigned integer of type `ty`, saturating
    /// (truncates toward zero; NaN -> 0; out-of-range -> clamped) -- `FCVTZU`.
    pub fn convert_to_uint_sat(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::ConvertToUIntSat, dest, op1)
    }

    /// Round a floating-point `value` to an integral value (keeping its FP type)
    /// per the `mode` (an `fp_rounding_mode` selector value).
    pub fn fp_round(&mut self, value: OperandId, mode: u32) -> OperandId {
        let ty = self.operand(value).ty;
        let dest = self.local(ty);
        let mode_const = self.const_i32(i32::from_ne_bytes(mode.to_ne_bytes()));
        self.emit2(Instruction::FpRound, dest, value, mode_const)
    }

    // -----------------------------------------------------------------------
    // Extension operations
    // -----------------------------------------------------------------------

    /// Sign-extend from 8 bits.
    pub fn sign_extend8(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::SignExtend8, dest, op1)
    }

    /// Sign-extend from 16 bits.
    pub fn sign_extend16(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::SignExtend16, dest, op1)
    }

    /// Sign-extend from 32 bits.
    pub fn sign_extend32(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::SignExtend32, dest, op1)
    }

    /// Zero-extend from 8 bits.
    pub fn zero_extend8(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::ZeroExtend8, dest, op1)
    }

    /// Zero-extend from 16 bits.
    pub fn zero_extend16(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::ZeroExtend16, dest, op1)
    }

    /// Zero-extend from 32 bits.
    pub fn zero_extend32(&mut self, ty: OperandType, op1: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::ZeroExtend32, dest, op1)
    }

    // -----------------------------------------------------------------------
    // Copy
    // -----------------------------------------------------------------------

    /// Copy a value to a new local.
    pub fn copy(&mut self, op1: OperandId) -> OperandId {
        let ty = self.operand(op1).ty;
        let dest = self.local(ty);
        self.emit1(Instruction::Copy, dest, op1)
    }

    /// Copy to a specific destination operand (register or numbered local).
    pub fn copy_to(&mut self, dest: OperandId, op1: OperandId) -> OperandId {
        self.emit1(Instruction::Copy, dest, op1)
    }

    // -----------------------------------------------------------------------
    // Conditional select
    // -----------------------------------------------------------------------

    /// Conditional select: `dest = op1 ? op2 : op3`.
    pub fn conditional_select(
        &mut self,
        op1: OperandId,
        op2: OperandId,
        op3: OperandId,
    ) -> OperandId {
        let ty = self.operand(op2).ty;
        let dest = self.local(ty);
        self.emit3(Instruction::ConditionalSelect, dest, op1, op2, op3)
    }

    // -----------------------------------------------------------------------
    // Memory operations
    // -----------------------------------------------------------------------

    /// Load from address.
    pub fn load(&mut self, ty: OperandType, address: OperandId) -> OperandId {
        let dest = self.local(ty);
        self.emit1(Instruction::Load, dest, address)
    }

    /// Load 16-bit value from address.
    pub fn load16(&mut self, address: OperandId) -> OperandId {
        let dest = self.local(OperandType::I32);
        self.emit1(Instruction::Load16, dest, address)
    }

    /// Load 8-bit value from address.
    pub fn load8(&mut self, address: OperandId) -> OperandId {
        let dest = self.local(OperandType::I32);
        self.emit1(Instruction::Load8, dest, address)
    }

    /// Load function argument at index.
    pub fn load_argument(&mut self, ty: OperandType, index: i32) -> OperandId {
        let dest = self.local(ty);
        let idx = self.const_i32(index);
        self.emit1(Instruction::LoadArgument, dest, idx)
    }

    /// Load a readonly field at constant byte offset from `NativeContext`.
    pub fn load_context_readonly(&mut self, ty: OperandType, offset: i64) -> OperandId {
        let dest = self.local(ty);
        let off = self.const_i64(offset);
        self.emit1(Instruction::LoadContextReadonly, dest, off)
    }

    /// Load the immutable guest-address-space host base (`NativeContext.memory_base`).
    pub fn load_memory_base(&mut self) -> OperandId {
        let dest = self.local(OperandType::I64);
        self.emit0(Instruction::LoadMemoryBase, dest)
    }

    /// Reload register state from the native context.
    pub fn load_from_context(&mut self) {
        self.needs_new_block = true;
        self.emit0(Instruction::LoadFromContext, OperandId::NONE);
    }

    /// Store value to address.
    pub fn store(&mut self, address: OperandId, value: OperandId) {
        self.emit2(Instruction::Store, OperandId::NONE, address, value);
    }

    /// Store 16-bit value to address.
    pub fn store16(&mut self, address: OperandId, value: OperandId) {
        self.emit2(Instruction::Store16, OperandId::NONE, address, value);
    }

    /// Store 8-bit value to address.
    pub fn store8(&mut self, address: OperandId, value: OperandId) {
        self.emit2(Instruction::Store8, OperandId::NONE, address, value);
    }

    /// Flush register state to the native context.
    pub fn store_to_context(&mut self) {
        self.emit0(Instruction::StoreToContext, OperandId::NONE);
        self.needs_new_block = true;
    }

    /// Memory barrier.
    pub fn memory_barrier(&mut self) {
        self.emit0(Instruction::MemoryBarrier, OperandId::NONE);
    }

    /// Compiler-only memory barrier (no hardware fence on x86-64).
    pub fn compiler_barrier(&mut self) {
        self.emit0(Instruction::CompilerBarrier, OperandId::NONE);
    }

    // -----------------------------------------------------------------------
    // Compare-and-swap
    // -----------------------------------------------------------------------

    /// Atomic compare-and-swap (word/dword).
    pub fn compare_and_swap(
        &mut self,
        address: OperandId,
        expected: OperandId,
        desired: OperandId,
    ) -> OperandId {
        let ty = self.operand(desired).ty;
        let dest = self.local(ty);
        self.emit3(
            Instruction::CompareAndSwap,
            dest,
            address,
            expected,
            desired,
        )
    }

    /// Atomic compare-and-swap (16-bit).
    pub fn compare_and_swap16(
        &mut self,
        address: OperandId,
        expected: OperandId,
        desired: OperandId,
    ) -> OperandId {
        let dest = self.local(OperandType::I32);
        self.emit3(
            Instruction::CompareAndSwap16,
            dest,
            address,
            expected,
            desired,
        )
    }

    /// Atomic compare-and-swap (8-bit).
    pub fn compare_and_swap8(
        &mut self,
        address: OperandId,
        expected: OperandId,
        desired: OperandId,
    ) -> OperandId {
        let dest = self.local(OperandType::I32);
        self.emit3(
            Instruction::CompareAndSwap8,
            dest,
            address,
            expected,
            desired,
        )
    }

    // -----------------------------------------------------------------------
    // Atomic read-modify-write
    // -----------------------------------------------------------------------

    /// Atomic read-modify-write (32/64-bit), returning the previous memory value.
    pub fn atomic_rmw(
        &mut self,
        op: AtomicRmwOp,
        address: OperandId,
        operand: OperandId,
    ) -> OperandId {
        let ty = self.operand(operand).ty;
        let dest = self.local(ty);
        let op_const = self.const_i32(i32::from(op as u8));
        self.emit3(Instruction::AtomicRmw, dest, address, operand, op_const)
    }

    /// Atomic read-modify-write (16-bit), returning the zero-extended previous value.
    pub fn atomic_rmw16(
        &mut self,
        op: AtomicRmwOp,
        address: OperandId,
        operand: OperandId,
    ) -> OperandId {
        let dest = self.local(OperandType::I32);
        let op_const = self.const_i32(i32::from(op as u8));
        self.emit3(Instruction::AtomicRmw16, dest, address, operand, op_const)
    }

    /// Atomic read-modify-write (8-bit), returning the zero-extended previous value.
    pub fn atomic_rmw8(
        &mut self,
        op: AtomicRmwOp,
        address: OperandId,
        operand: OperandId,
    ) -> OperandId {
        let dest = self.local(OperandType::I32);
        let op_const = self.const_i32(i32::from(op as u8));
        self.emit3(Instruction::AtomicRmw8, dest, address, operand, op_const)
    }

    // -----------------------------------------------------------------------
    // Call / Return / Tailcall
    // -----------------------------------------------------------------------

    /// Call a function pointer with the given arguments.
    pub fn call(
        &mut self,
        address: OperandId,
        return_type: OperandType,
        args: &[OperandId],
    ) -> OperandId {
        let mut sources = Vec::with_capacity(args.len() + 1);
        sources.push(address);
        sources.extend_from_slice(args);

        if return_type == OperandType::None {
            self.emit_n(Instruction::Call, OperandId::NONE, &sources)
        } else {
            let dest = self.local(return_type);
            self.emit_n(Instruction::Call, dest, &sources)
        }
    }

    /// Tail-call: jump to function address without returning.
    pub fn tailcall(&mut self, address: OperandId, args: &[OperandId]) {
        let mut sources = Vec::with_capacity(args.len() + 1);
        sources.push(address);
        sources.extend_from_slice(args);

        self.emit_n(Instruction::Tailcall, OperandId::NONE, &sources);
        self.needs_new_block = true;
    }

    /// Return (no value).
    pub fn return_void(&mut self) {
        self.emit0(Instruction::Return, OperandId::NONE);
        self.needs_new_block = true;
    }

    /// Return with a value.
    pub fn return_value(&mut self, op1: OperandId) {
        self.emit1(Instruction::Return, OperandId::NONE, op1);
        self.needs_new_block = true;
    }

    /// Call the guest function at `target` natively. Whatever is emitted next
    /// runs once the callee returns to the guest address `return_address`, which
    /// must be a constant.
    pub fn guest_call(&mut self, target: OperandId, return_address: OperandId) {
        self.emit2(
            Instruction::GuestCall,
            OperandId::NONE,
            target,
            return_address,
        );
    }

    /// Return from the guest function to the guest address `target`.
    pub fn guest_return(&mut self, target: OperandId) {
        self.emit1(Instruction::GuestReturn, OperandId::NONE, target);
        self.needs_new_block = true;
    }

    // -----------------------------------------------------------------------
    // Branch / Label
    // -----------------------------------------------------------------------

    /// Unconditional branch to label.
    pub fn branch(&mut self, label: OperandId) {
        self.new_next_block_if_needed();
        self.branch_to_label(label, true, BasicBlockFrequency::Default);
    }

    /// Conditional branch: `if (op1 comp op2) goto label`.
    pub fn branch_if(
        &mut self,
        label: OperandId,
        op1: OperandId,
        op2: OperandId,
        comp: Comparison,
        false_freq: BasicBlockFrequency,
    ) {
        let comp_const = self.const_i32(comp as i32);
        self.emit3(Instruction::BranchIf, OperandId::NONE, op1, op2, comp_const);
        self.branch_to_label(label, false, false_freq);
    }

    /// Branch if false: `if (op1 == 0) goto label`.
    pub fn branch_if_false(
        &mut self,
        label: OperandId,
        op1: OperandId,
        false_freq: BasicBlockFrequency,
    ) {
        let ty = self.operand(op1).ty;
        let zero = self.const_typed(ty, 0);
        self.branch_if(label, op1, zero, Comparison::Equal, false_freq);
    }

    /// Branch if true: `if (op1 != 0) goto label`.
    pub fn branch_if_true(
        &mut self,
        label: OperandId,
        op1: OperandId,
        false_freq: BasicBlockFrequency,
    ) {
        let ty = self.operand(op1).ty;
        let zero = self.const_typed(ty, 0);
        self.branch_if(label, op1, zero, Comparison::NotEqual, false_freq);
    }

    /// Jump to the guest address `target` within the function: if `cases[index]` has
    /// that address, `goto` its label, and otherwise `goto default`. `index` and
    /// `target` are `I64`, and only the low 32 bits of `index` count.
    pub fn branch_table(
        &mut self,
        index: OperandId,
        target: OperandId,
        default: OperandId,
        cases: &[(u64, OperandId)],
    ) {
        let mut sources = Vec::with_capacity(cases.len() + 2);
        sources.extend([index, target]);
        for &(address, _) in cases {
            sources.push(self.const_i64(i64::from_ne_bytes(address.to_ne_bytes())));
        }
        self.emit_n(Instruction::BranchTable, OperandId::NONE, &sources);
        self.branch_to_label(default, true, BasicBlockFrequency::Default);
        for &(_, label) in cases {
            let case_block = self.branch_target_block(label);
            let curr = self.current_block;
            self.blocks[curr.index() as usize].add_case_successor(case_block);
            self.blocks[case_block.index() as usize]
                .predecessors
                .push(curr);
        }
    }

    /// Mark a label at the current point.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn mark_label(&mut self, label: OperandId, next_freq: BasicBlockFrequency) {
        self.next_block_freq = next_freq;

        if let Some(block_id) = self.find_label_block(label) {
            // Label already allocated from a forward branch -- use that block.
            self.blocks[block_id.index() as usize].index = self.blocks_count as i32;
            self.add_block_to_list(block_id);
            self.next_block(block_id);
        } else {
            // Label seen for the first time at the mark point.
            self.new_next_block();
            self.add_label(label, self.current_block);
        }
    }

    // -----------------------------------------------------------------------
    // Vector operations
    // -----------------------------------------------------------------------

    /// Create a scalar vector (insert scalar into zeroed V128).
    pub fn vector_create_scalar(&mut self, value: OperandId) -> OperandId {
        let dest = self.local(OperandType::V128);
        self.emit1(Instruction::VectorCreateScalar, dest, value)
    }

    /// Extract element from vector.
    pub fn vector_extract(&mut self, ty: OperandType, vector: OperandId, index: i32) -> OperandId {
        let dest = self.local(ty);
        let idx = self.const_i32(index);
        self.emit2(Instruction::VectorExtract, dest, vector, idx)
    }

    /// Extract 16-bit element from vector.
    pub fn vector_extract16(&mut self, vector: OperandId, index: i32) -> OperandId {
        let dest = self.local(OperandType::I32);
        let idx = self.const_i32(index);
        self.emit2(Instruction::VectorExtract16, dest, vector, idx)
    }

    /// Extract 8-bit element from vector.
    pub fn vector_extract8(&mut self, vector: OperandId, index: i32) -> OperandId {
        let dest = self.local(OperandType::I32);
        let idx = self.const_i32(index);
        self.emit2(Instruction::VectorExtract8, dest, vector, idx)
    }

    /// Insert element into vector.
    pub fn vector_insert(&mut self, vector: OperandId, value: OperandId, index: i32) -> OperandId {
        let dest = self.local(OperandType::V128);
        let idx = self.const_i32(index);
        self.emit3(Instruction::VectorInsert, dest, vector, value, idx)
    }

    /// Insert 16-bit element into vector.
    pub fn vector_insert16(
        &mut self,
        vector: OperandId,
        value: OperandId,
        index: i32,
    ) -> OperandId {
        let dest = self.local(OperandType::V128);
        let idx = self.const_i32(index);
        self.emit3(Instruction::VectorInsert16, dest, vector, value, idx)
    }

    /// Insert 8-bit element into vector.
    pub fn vector_insert8(&mut self, vector: OperandId, value: OperandId, index: i32) -> OperandId {
        let dest = self.local(OperandType::V128);
        let idx = self.const_i32(index);
        self.emit3(Instruction::VectorInsert8, dest, vector, value, idx)
    }

    /// Create all-ones vector.
    pub fn vector_one(&mut self) -> OperandId {
        let dest = self.local(OperandType::V128);
        self.emit0(Instruction::VectorOne, dest)
    }

    /// Create zero vector.
    pub fn vector_zero(&mut self) -> OperandId {
        let dest = self.local(OperandType::V128);
        self.emit0(Instruction::VectorZero, dest)
    }

    /// Zero upper 64 bits of vector.
    pub fn vector_zero_upper64(&mut self, vector: OperandId) -> OperandId {
        let dest = self.local(OperandType::V128);
        self.emit1(Instruction::VectorZeroUpper64, dest, vector)
    }

    /// Zero upper 96 bits of vector.
    pub fn vector_zero_upper96(&mut self, vector: OperandId) -> OperandId {
        let dest = self.local(OperandType::V128);
        self.emit1(Instruction::VectorZeroUpper96, dest, vector)
    }

    // -----------------------------------------------------------------------
    // Intrinsic helpers
    // -----------------------------------------------------------------------

    /// Emit an intrinsic returning V128.
    pub fn add_intrinsic(&mut self, intrin: Intrinsic, args: &[OperandId]) -> OperandId {
        let dest = self.local(OperandType::V128);
        self.emit_intrinsic(intrin, dest, args)
    }

    /// Emit an intrinsic returning I32.
    pub fn add_intrinsic_int(&mut self, intrin: Intrinsic, args: &[OperandId]) -> OperandId {
        let dest = self.local(OperandType::I32);
        self.emit_intrinsic(intrin, dest, args)
    }

    /// Emit an intrinsic returning I64.
    pub fn add_intrinsic_long(&mut self, intrin: Intrinsic, args: &[OperandId]) -> OperandId {
        let dest = self.local(OperandType::I64);
        self.emit_intrinsic(intrin, dest, args)
    }

    /// Emit an intrinsic with no return value.
    pub fn add_intrinsic_no_ret(&mut self, intrin: Intrinsic, args: &[OperandId]) {
        self.emit_intrinsic(intrin, OperandId::NONE, args);
    }

    // -----------------------------------------------------------------------
    // Block / label management (private)
    // -----------------------------------------------------------------------

    /// Ensure a block exists before emitting operations.
    fn new_next_block_if_needed(&mut self) {
        if self.needs_new_block {
            self.new_next_block();
        }
    }

    /// Create a new block and make it the current block.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn new_next_block(&mut self) {
        let block = BasicBlock::new(self.blocks_count as i32);
        let block_id = self.alloc_block(block);
        self.add_block_to_list(block_id);
        self.next_block(block_id);
    }

    /// Transition to the next block, linking control flow.
    fn next_block(&mut self, next_block_id: BasicBlockId) {
        if !self.current_block.is_none() {
            let curr_succ = self.blocks[self.current_block.index() as usize].successors_count();
            if curr_succ == 0 && !self.ends_with_unconditional(self.current_block) {
                self.blocks[self.current_block.index() as usize].add_successor(next_block_id);
                self.blocks[next_block_id.index() as usize]
                    .predecessors
                    .push(self.current_block);

                if !self.if_block.is_none() {
                    let if_blk = self.if_block;
                    self.blocks[self.current_block.index() as usize].add_successor(if_blk);
                    self.blocks[if_blk.index() as usize]
                        .predecessors
                        .push(self.current_block);
                    self.if_block = BasicBlockId::NONE;
                }
            }
        }

        self.current_block = next_block_id;
        self.blocks[next_block_id.index() as usize].frequency = self.next_block_freq;
        self.needs_new_block = false;
        self.next_block_freq = BasicBlockFrequency::Default;
    }

    /// Add a block to the doubly-linked block list.
    fn add_block_to_list(&mut self, block_id: BasicBlockId) {
        if self.blocks_first.is_none() {
            self.blocks_first = block_id;
        }
        if !self.blocks_last.is_none() {
            self.blocks[self.blocks_last.index() as usize].list_next = block_id;
            self.blocks[block_id.index() as usize].list_prev = self.blocks_last;
        }
        self.blocks_last = block_id;
        self.blocks_count += 1;
    }

    /// Check if the last operation in a block is an unconditional return/tailcall.
    fn ends_with_unconditional(&self, block_id: BasicBlockId) -> bool {
        let block = &self.blocks[block_id.index() as usize];
        let last = block.operations_last;
        if last.is_none() {
            return false;
        }
        let inst = self.operations[last.index() as usize].instruction;
        matches!(
            inst,
            Instruction::Return | Instruction::Tailcall | Instruction::GuestReturn
        )
    }

    /// Branch to the block associated with a label.
    fn branch_to_label(&mut self, label: OperandId, uncond: bool, next_freq: BasicBlockFrequency) {
        let branch_block = self.branch_target_block(label);

        if uncond {
            let curr = self.current_block;
            self.blocks[curr.index() as usize].add_successor(branch_block);
            self.blocks[branch_block.index() as usize]
                .predecessors
                .push(curr);
        } else {
            self.if_block = branch_block;
        }

        self.needs_new_block = true;
        self.next_block_freq = next_freq;
    }

    /// The block associated with a label, which may still have to be marked.
    fn branch_target_block(&mut self, label: OperandId) -> BasicBlockId {
        self.find_label_block(label).unwrap_or_else(|| {
            let block = BasicBlock::new(-1); // Index assigned later.
            let block_id = self.alloc_block(block);
            self.add_label(label, block_id);
            block_id
        })
    }

    /// Find the block associated with a label.
    fn find_label_block(&self, label: OperandId) -> Option<BasicBlockId> {
        self.labels
            .iter()
            .find(|(l, _)| *l == label)
            .map(|(_, b)| *b)
    }

    /// Make the block previously marked at `label` the CFG entry block (instead
    /// of the first block emitted). Used by multi-block function translation when
    /// the entry address is reached by a backward branch, so its block is not the
    /// lowest-address one. A no-op if the label was never marked.
    pub fn set_entry_block_for_label(&mut self, label: OperandId) {
        if let Some(block) = self.find_label_block(label) {
            self.entry_override = Some(block);
        }
    }

    /// Register a label -> block mapping.
    fn add_label(&mut self, label: OperandId, block: BasicBlockId) {
        self.labels.push((label, block));
    }
}

impl Default for EmitterContext {
    fn default() -> Self {
        Self::new()
    }
}
