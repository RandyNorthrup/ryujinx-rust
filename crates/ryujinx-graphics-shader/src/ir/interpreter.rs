// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Interpreter for the IR, which tests use to check what the emitted code computes.

use std::collections::HashMap;

use super::{Instruction, IrFunction, IrNode, Operand, OperandType, Operation, StorageKind};

/// Values of registers, local variables and arguments.
pub type Values = HashMap<Operand, u32>;

/// Returns the IR boolean for `value`.
#[must_use]
pub const fn truth(value: bool) -> u32 {
    if value { u32::MAX } else { 0 }
}

/// Runs code that accesses no memory until it returns, and returns the returned value.
///
/// # Panics
///
/// Panics if the code reads a value that was not set, or has unsupported instructions.
pub fn run(code: &[IrNode], values: &mut Values) -> Option<u32> {
    run_with_memory(code, values, &mut |op, _| {
        panic!("unexpected access {op:?}")
    })
}

/// Like [`run`], with `access` to perform the operations on memory and other lanes, and the
/// calls. It gets the values of the sources and returns the result.
///
/// # Panics
///
/// Panics if the code reads a value that was not set, or has unsupported instructions.
pub fn run_with_memory(
    code: &[IrNode],
    values: &mut Values,
    access: &mut dyn FnMut(&Operation, &[u32]) -> u32,
) -> Option<u32> {
    let ops: Vec<&Operation> = code
        .iter()
        .map(|node| match node {
            IrNode::Op(op) => op,
            _ => panic!("unexpected node {node:?}"),
        })
        .collect();
    let labels: HashMap<Operand, usize> = ops
        .iter()
        .enumerate()
        .filter(|(_, op)| op.inst == Instruction::MARK_LABEL)
        .map(|(index, op)| (op.dests[0], index))
        .collect();
    let mut next = 0;

    while let Some(op) = ops.get(next) {
        next += 1;
        let src: Vec<u32> = op
            .sources
            .iter()
            .map(|source| match source.op_type {
                OperandType::Constant => source.value as u32,
                _ => *values
                    .get(source)
                    .unwrap_or_else(|| panic!("{source:?} of {:?} is not set", op.inst)),
            })
            .collect();
        let is_taken = match op.inst {
            Instruction::RETURN => return src.first().copied(),
            Instruction::MARK_LABEL => continue,
            Instruction::BRANCH => true,
            Instruction::BRANCH_IF_FALSE => src[0] == 0,
            Instruction::BRANCH_IF_TRUE => src[0] != 0,
            inst => {
                let is_access = op.storage_kind != StorageKind::None
                    || matches!(
                        inst,
                        Instruction::CALL
                            | Instruction::BALLOT
                            | Instruction::SHUFFLE
                            | Instruction::SUBGROUP_REDUCE
                            | Instruction::VOTE_ALL
                    );
                let value = if is_access {
                    access(op, &src)
                } else {
                    evaluate(inst, &src)
                };
                if let Some(&dest) = op.dest() {
                    values.insert(dest, value);
                }
                continue;
            }
        };
        if is_taken {
            next = labels[&op.dests[0]];
        }
    }
    None
}

/// Like [`run_with_memory`], for a function with blocks.
///
/// # Panics
///
/// Panics if the code reads a value that was not set, or has unsupported instructions.
pub fn run_function(
    function: &IrFunction,
    arguments: &[u32],
    access: &mut dyn FnMut(&Operation, &[u32]) -> u32,
) -> Option<u32> {
    let label = |block: usize| Operand::label(block as i32);
    let mut code = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        code.push(IrNode::Op(Operation::with_dest(
            Instruction::MARK_LABEL,
            Some(label(index)),
            Vec::new(),
        )));
        code.extend(block.operations.iter().cloned());
        if let (Some(target), Some(IrNode::Op(op))) = (block.branch(), code.last_mut()) {
            op.dests = vec![label(target)];
        }
    }
    let mut values = (0..)
        .map(Operand::argument)
        .zip(arguments.iter().copied())
        .collect();
    run_with_memory(&code, &mut values, access)
}

/// Computes the result of an instruction that has no side effects.
///
/// Shifts only use the lower five bits of the count, like on most hosts.
///
/// # Panics
///
/// Panics if the instruction is not supported.
#[must_use]
pub fn evaluate(inst: Instruction, src: &[u32]) -> u32 {
    if inst.contains(Instruction::FP32) {
        return evaluate_fp32(inst.difference(Instruction::FP32), src);
    }
    let signed = |index: usize| src[index] as i32;
    match inst {
        Instruction::COPY => src[0],
        Instruction::ADD => src[0].wrapping_add(src[1]),
        Instruction::SUBTRACT => src[0].wrapping_sub(src[1]),
        Instruction::NEGATE => src[0].wrapping_neg(),
        Instruction::MULTIPLY => src[0].wrapping_mul(src[1]),
        Instruction::MULTIPLY_HIGH_U32 => ((u64::from(src[0]) * u64::from(src[1])) >> 32) as u32,
        Instruction::MINIMUM => signed(0).min(signed(1)) as u32,
        Instruction::MINIMUM_U32 => src[0].min(src[1]),
        Instruction::MAXIMUM => signed(0).max(signed(1)) as u32,
        Instruction::MAXIMUM_U32 => src[0].max(src[1]),
        Instruction::BITWISE_AND => src[0] & src[1],
        Instruction::BITWISE_OR => src[0] | src[1],
        Instruction::BITWISE_EXCLUSIVE_OR => src[0] ^ src[1],
        Instruction::BITWISE_NOT => !src[0],
        Instruction::FIND_LSB => match src[0] {
            0 => u32::MAX,
            value => value.trailing_zeros(),
        },
        // This is -1 for 0.
        Instruction::FIND_MSB_U32 => 31_u32.wrapping_sub(src[0].leading_zeros()),
        Instruction::SHIFT_LEFT => src[0].wrapping_shl(src[1]),
        Instruction::SHIFT_RIGHT_S32 => signed(0).wrapping_shr(src[1]) as u32,
        Instruction::SHIFT_RIGHT_U32 => src[0].wrapping_shr(src[1]),
        Instruction::COMPARE_EQUAL => truth(src[0] == src[1]),
        Instruction::COMPARE_NOT_EQUAL => truth(src[0] != src[1]),
        Instruction::COMPARE_LESS => truth(signed(0) < signed(1)),
        Instruction::COMPARE_LESS_U32 => truth(src[0] < src[1]),
        Instruction::COMPARE_LESS_OR_EQUAL => truth(signed(0) <= signed(1)),
        Instruction::COMPARE_LESS_OR_EQUAL_U32 => truth(src[0] <= src[1]),
        Instruction::COMPARE_GREATER => truth(signed(0) > signed(1)),
        Instruction::COMPARE_GREATER_U32 => truth(src[0] > src[1]),
        Instruction::COMPARE_GREATER_OR_EQUAL => truth(signed(0) >= signed(1)),
        Instruction::COMPARE_GREATER_OR_EQUAL_U32 => truth(src[0] >= src[1]),
        Instruction::CONDITIONAL_SELECT => src[if src[0] == 0 { 2 } else { 1 }],
        _ => panic!("unexpected instruction {inst:?}"),
    }
}

#[allow(clippy::float_cmp)] // The comparisons of the IR are exact.
fn evaluate_fp32(inst: Instruction, src: &[u32]) -> u32 {
    const SIGN: u32 = 1 << 31;
    let float = |index: usize| f32::from_bits(src[index]);
    match inst {
        Instruction::ABSOLUTE => src[0] & !SIGN,
        Instruction::NEGATE => src[0] ^ SIGN,
        Instruction::ADD => (float(0) + float(1)).to_bits(),
        Instruction::MULTIPLY => (float(0) * float(1)).to_bits(),
        Instruction::FUSED_MULTIPLY_ADD => float(0).mul_add(float(1), float(2)).to_bits(),
        Instruction::MINIMUM => float(0).min(float(1)).to_bits(),
        Instruction::MAXIMUM => float(0).max(float(1)).to_bits(),
        Instruction::COMPARE_EQUAL => truth(float(0) == float(1)),
        Instruction::COMPARE_LESS => truth(float(0) < float(1)),
        _ => panic!("unexpected FP32 instruction {inst:?}"),
    }
}
