// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Intermediate Representation (IR) types for the `ARMeilleure` JIT compiler.
//!
//! This module contains the core IR data structures: instructions, intrinsics,
//! operands, operations, and basic blocks. These types form the intermediate
//! representation used between the architecture-specific decoders and the
//! code generators.
//!
//! Ported from the C# `ARMeilleure.IntermediateRepresentation` namespace.

mod basic_block;
mod basic_block_frequency;
mod comparison;
mod instruction;
mod intrinsic;
mod multiplier;
mod operand;
mod operand_kind;
mod operand_list;
mod operand_type;
mod operation;
mod register_type;

pub use basic_block::{BasicBlock, BasicBlockId, PhiOperation, PhiOperationMut};
pub use basic_block_frequency::BasicBlockFrequency;
pub use comparison::Comparison;
pub use instruction::{AtomicRmwOp, Instruction};
pub use intrinsic::Intrinsic;
pub use multiplier::Multiplier;
pub use operand::{
    MemoryOperand, OperandData, OperandId, Symbol, SymbolType, factory as operand_factory,
};
pub use operand_kind::OperandKind;
pub use operand_list::{IntoIter as OperandListIntoIter, OperandList};
pub use operand_type::OperandType;
pub use operation::{OperationData, OperationId, factory as operation_factory};
pub use register_type::{Register, RegisterType};
