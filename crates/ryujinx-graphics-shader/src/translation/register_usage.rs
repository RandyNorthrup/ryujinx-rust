// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Register liveness analysis.
//!
//! Computes which registers are live-in (need loading from context) and
//! live-out (need storing back) for each function in the shader. The
//! result is used to add `Copy` instructions that move values between
//! argument locals and register operands at function entry/exit.

use crate::ir::{
    BasicBlock, Instruction, IrNode, Operand, OperandType, Operation, Register, RegisterType,
};

use super::control_flow_graph::ControlFlowGraph;

// ----- Register mask helpers -----

const _GPRS_COUNT: usize = 256;

const GPR_MASKS: usize = 4;
const PRED_MASKS: usize = 1;
const FLAG_MASKS: usize = 1;
const UGPR_MASKS: usize = 1;
const UPRED_MASKS: usize = 1;
const TOTAL_MASKS: usize = GPR_MASKS + PRED_MASKS + FLAG_MASKS + UGPR_MASKS + UPRED_MASKS;

/// 8-element register bitmask (4 x 64-bit GPR, 1 pred, 1 flag, 1 ugpr, 1 upred).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RegisterMask {
    gpr0: i64,
    gpr1: i64,
    gpr2: i64,
    gpr3: i64,
    pred: i64,
    flag: i64,
    ugpr: i64,
    upred: i64,
}

impl RegisterMask {
    const ZERO: Self = Self {
        gpr0: 0,
        gpr1: 0,
        gpr2: 0,
        gpr3: 0,
        pred: 0,
        flag: 0,
        ugpr: 0,
        upred: 0,
    };

    const ALL_ONES: Self = Self {
        gpr0: -1,
        gpr1: -1,
        gpr2: -1,
        gpr3: -1,
        pred: -1,
        flag: -1,
        ugpr: -1,
        upred: -1,
    };

    #[allow(clippy::cast_sign_loss)]
    const fn get(self, index: usize) -> i64 {
        match index {
            0 => self.gpr0,
            1 => self.gpr1,
            2 => self.gpr2,
            3 => self.gpr3,
            4 => self.pred,
            5 => self.flag,
            6 => self.ugpr,
            7 => self.upred,
            _ => 0,
        }
    }
}

impl std::ops::BitAnd for RegisterMask {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self {
            gpr0: self.gpr0 & rhs.gpr0,
            gpr1: self.gpr1 & rhs.gpr1,
            gpr2: self.gpr2 & rhs.gpr2,
            gpr3: self.gpr3 & rhs.gpr3,
            pred: self.pred & rhs.pred,
            flag: self.flag & rhs.flag,
            ugpr: self.ugpr & rhs.ugpr,
            upred: self.upred & rhs.upred,
        }
    }
}

impl std::ops::BitAndAssign for RegisterMask {
    fn bitand_assign(&mut self, rhs: Self) {
        *self = *self & rhs;
    }
}

impl std::ops::BitOr for RegisterMask {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self {
            gpr0: self.gpr0 | rhs.gpr0,
            gpr1: self.gpr1 | rhs.gpr1,
            gpr2: self.gpr2 | rhs.gpr2,
            gpr3: self.gpr3 | rhs.gpr3,
            pred: self.pred | rhs.pred,
            flag: self.flag | rhs.flag,
            ugpr: self.ugpr | rhs.ugpr,
            upred: self.upred | rhs.upred,
        }
    }
}

impl std::ops::BitOrAssign for RegisterMask {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

impl std::ops::Not for RegisterMask {
    type Output = Self;
    fn not(self) -> Self {
        Self {
            gpr0: !self.gpr0,
            gpr1: !self.gpr1,
            gpr2: !self.gpr2,
            gpr3: !self.gpr3,
            pred: !self.pred,
            flag: !self.flag,
            ugpr: !self.ugpr,
            upred: !self.upred,
        }
    }
}

/// Creates a mask with a single register bit set.
#[allow(
    clippy::missing_const_for_fn,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn get_mask(reg: Register) -> RegisterMask {
    let mut m = RegisterMask::ZERO;
    match reg.reg_type {
        RegisterType::Gpr => {
            let idx = reg.index as usize;
            let word = idx >> 6;
            let bit = (idx & 0x3f) as i64;
            match word {
                0 => m.gpr0 = 1i64 << bit,
                1 => m.gpr1 = 1i64 << bit,
                2 => m.gpr2 = 1i64 << bit,
                3 => m.gpr3 = 1i64 << bit,
                _ => {}
            }
        }
        RegisterType::Predicate => m.pred = 1i64 << i64::from(reg.index),
        RegisterType::Flag => m.flag = 1i64 << i64::from(reg.index),
        RegisterType::Uniform => m.ugpr = 1i64 << i64::from(reg.index),
        RegisterType::UniformPredicate => m.upred = 1i64 << i64::from(reg.index),
        RegisterType::Shadow => {}
    }
    m
}

/// Exchanges `masks[idx]` with `value`, returns `true` if changed.
fn exchange(masks: &mut [RegisterMask], idx: usize, value: RegisterMask) -> bool {
    let old = masks[idx];
    masks[idx] = value;
    old != value
}

/// Returns the register type and base index for the i-th mask slot.
const fn get_reg_type_and_base(i: usize) -> (RegisterType, i32) {
    if i < GPR_MASKS {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let base = (i * 64) as i32;
        (RegisterType::Gpr, base)
    } else if i == GPR_MASKS {
        (RegisterType::Predicate, 0)
    } else if i == GPR_MASKS + PRED_MASKS {
        (RegisterType::Flag, 0)
    } else if i == GPR_MASKS + PRED_MASKS + FLAG_MASKS {
        (RegisterType::Uniform, 0)
    } else {
        (RegisterType::UniformPredicate, 0)
    }
}

// ----- Public API -----

/// Per-function register usage: which registers must be loaded/stored.
#[derive(Debug, Clone)]
pub struct FunctionRegisterUsage {
    /// Registers read before any definition inside the function.
    pub in_arguments: Vec<Register>,
    /// Registers written that are live out of the function.
    pub out_arguments: Vec<Register>,
}

/// Performs register liveness analysis on the given CFG and returns the
/// list of live-in and live-out registers.
///
/// This inserts `Copy` instructions at function entry (to load live-in
/// registers from argument locals) and before return instructions (to
/// store live-out registers into argument locals).
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
pub fn run_pass(cfg: &mut ControlFlowGraph) -> FunctionRegisterUsage {
    let block_count = cfg.blocks.len();
    let mut in_arguments: Vec<Register> = Vec::new();
    let mut out_arguments: Vec<Register> = Vec::new();

    // Compute local register inputs and outputs per block.
    let mut local_inputs = vec![RegisterMask::ZERO; block_count];
    let mut local_outputs = vec![RegisterMask::ZERO; block_count];

    for blk_idx in 0..block_count {
        for op_idx in 0..cfg.blocks[blk_idx].operations.len() {
            // Includes texture operations (C# `TextureOperation : Operation`).
            if let Some(operation) = cfg.blocks[blk_idx].operations[op_idx].as_operation() {
                for src in &operation.sources {
                    if src.op_type == OperandType::Register {
                        local_inputs[blk_idx] |= get_mask(src.register()) & !local_outputs[blk_idx];
                    }
                }
                for dest in &operation.dests {
                    if dest.op_type == OperandType::Register {
                        local_outputs[blk_idx] |= get_mask(dest.register());
                    }
                }
            }
        }
    }

    // Compute global register inputs/outputs (iterative dataflow).
    let mut global_cmn_outputs = vec![RegisterMask::ZERO; block_count];
    let mut global_inputs = vec![RegisterMask::ZERO; block_count];
    let mut global_outputs = vec![RegisterMask::ZERO; block_count];

    let mut all_outputs = RegisterMask::ZERO;
    let mut all_cmn_outputs = RegisterMask::ALL_ONES;

    let mut first_pass = true;

    loop {
        let mut modified = false;

        // Forward pass: compute outputs.
        for po_idx in (0..cfg.post_order_blocks.len()).rev() {
            let blk_idx = cfg.post_order_blocks[po_idx];
            let preds = &cfg.blocks[blk_idx].predecessors;

            if !preds.is_empty() {
                let first_pred = preds[0];
                let mut cmn_outputs = local_outputs[first_pred] | global_cmn_outputs[first_pred];
                let mut outputs = global_outputs[first_pred];

                for &pred in &preds[1..] {
                    cmn_outputs &= local_outputs[pred] | global_cmn_outputs[pred];
                    outputs |= global_outputs[pred];
                }

                global_inputs[blk_idx] |= outputs & !cmn_outputs;

                if !first_pass {
                    cmn_outputs &= global_cmn_outputs[blk_idx];
                }

                if ends_with_return(&cfg.blocks[blk_idx]) {
                    all_cmn_outputs &= cmn_outputs | local_outputs[blk_idx];
                }

                if exchange(&mut global_cmn_outputs, blk_idx, cmn_outputs) {
                    modified = true;
                }

                outputs |= local_outputs[blk_idx];

                let new_global_out = global_outputs[blk_idx] | outputs;
                if exchange(&mut global_outputs, blk_idx, new_global_out) {
                    all_outputs |= outputs;
                    modified = true;
                }
            } else if exchange(&mut global_outputs, blk_idx, local_outputs[blk_idx]) {
                all_outputs |= local_outputs[blk_idx];
                modified = true;
            }
        }

        // Backward pass: compute inputs.
        for po_idx in 0..cfg.post_order_blocks.len() {
            let blk_idx = cfg.post_order_blocks[po_idx];
            let mut inputs = local_inputs[blk_idx];

            if let Some(next) = cfg.blocks[blk_idx].next() {
                inputs |= global_inputs[next];
            }
            if let Some(branch) = cfg.blocks[blk_idx].branch() {
                inputs |= global_inputs[branch];
            }

            inputs &= !global_cmn_outputs[blk_idx];

            let new_global_in = global_inputs[blk_idx] | inputs;
            if exchange(&mut global_inputs, blk_idx, new_global_in) {
                modified = true;
            }
        }

        first_pass = false;

        if !modified {
            break;
        }
    }

    // Insert load/store context copy instructions.
    for blk_idx in 0..block_count {
        let preds_empty = cfg.blocks[blk_idx].predecessors.is_empty();
        let is_return = ends_with_return(&cfg.blocks[blk_idx]);

        if preds_empty {
            let inputs = global_inputs[blk_idx] | (all_outputs & !all_cmn_outputs);
            load_locals(&mut cfg.blocks[blk_idx], inputs, &mut in_arguments);
        }

        if is_return {
            store_locals(
                &mut cfg.blocks[blk_idx],
                all_outputs,
                in_arguments.len(),
                &mut out_arguments,
            );
        }
    }

    FunctionRegisterUsage {
        in_arguments,
        out_arguments,
    }
}

/// Fixes up `Call` instructions by appending register argument operands
/// based on the callee's register usage.
pub fn fixup_calls(blocks: &mut [BasicBlock], frus: &[FunctionRegisterUsage]) {
    for block in blocks.iter_mut() {
        for node in &mut block.operations {
            if let Some(operation) = node.as_operation_mut() {
                if operation.inst != Instruction::CALL {
                    continue;
                }

                let func_id = operation.sources.first().map_or(0, |s| s.value);

                #[allow(clippy::cast_sign_loss)]
                let fru = &frus[func_id as usize];

                let in_regs: Vec<Operand> = fru
                    .in_arguments
                    .iter()
                    .map(|r| Operand::from_register(*r))
                    .collect();
                operation.append_sources(&in_regs);

                let mut out_regs = vec![Operand::undefined(); 1 + fru.out_arguments.len()];
                for (i, r) in fru.out_arguments.iter().enumerate() {
                    out_regs[1 + i] = Operand::from_register(*r);
                }
                operation.append_dests(&out_regs);
            }
        }
    }
}

// ----- Helper functions -----

fn ends_with_return(block: &BasicBlock) -> bool {
    block.last_op().is_some_and(|node| {
        if let IrNode::Op(op) = node {
            op.inst == Instruction::RETURN
        } else {
            false
        }
    })
}

/// Inserts `Copy` ops at block start: `register <- argument(i)`.
#[allow(clippy::cast_possible_wrap)]
fn load_locals(block: &mut BasicBlock, masks: RegisterMask, in_arguments: &mut Vec<Register>) {
    let fill_args = in_arguments.is_empty();
    let mut arg_index: i32 = 0;

    for i in 0..TOTAL_MASKS {
        let (reg_type, base_index) = get_reg_type_and_base(i);
        let mut mask = masks.get(i);

        while mask != 0 {
            let bit = mask.trailing_zeros() as i32;
            mask &= !(1i64 << bit);

            let reg = Register::new(base_index + bit, reg_type);

            if fill_args {
                in_arguments.push(reg);
            }

            let copy_op = Operation::new(
                Instruction::COPY,
                0,
                vec![Operand::from_register(reg)],
                vec![Operand::argument(arg_index)],
            );
            // Insert at block start (before existing ops).
            block
                .operations
                .insert(count_leading_phis(block), IrNode::Op(copy_op));

            arg_index += 1;
        }
    }
}

/// Inserts `Copy` ops before the last (return) instruction: `argument(i) <- register`.
#[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
fn store_locals(
    block: &mut BasicBlock,
    masks: RegisterMask,
    in_args_count: usize,
    out_arguments: &mut Vec<Register>,
) {
    let fill_args = out_arguments.is_empty();
    let mut arg_index = in_args_count as i32;
    // Insert position: before the last instruction (the return).
    let insert_pos = block.operations.len().saturating_sub(1);

    for i in 0..TOTAL_MASKS {
        let (reg_type, base_index) = get_reg_type_and_base(i);
        let mut mask = masks.get(i);

        while mask != 0 {
            let bit = mask.trailing_zeros() as i32;
            mask &= !(1i64 << bit);

            let reg = Register::new(base_index + bit, reg_type);

            if fill_args {
                out_arguments.push(reg);
            }

            let copy_op = Operation::new(
                Instruction::COPY,
                0,
                vec![Operand::argument(arg_index)],
                vec![Operand::from_register(reg)],
            );
            block.operations.insert(insert_pos, IrNode::Op(copy_op));

            arg_index += 1;
        }
    }
}

/// Counts leading phi nodes in a block (for inserting after them).
fn count_leading_phis(block: &BasicBlock) -> usize {
    block
        .operations
        .iter()
        .take_while(|n| matches!(n, IrNode::Phi(_)))
        .count()
}
