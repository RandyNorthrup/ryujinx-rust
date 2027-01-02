// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Intermediate representation for the shader translator.
//!
//! Provides an SSA-style IR with operations, operands, basic blocks,
//! and use-def chains.

pub mod basic_block;
mod function;
mod instruction;
#[cfg(test)]
pub mod interpreter;
mod io_variable;
mod ir_node;
mod operand;
mod operation;
mod storage_kind;
pub mod texture_flags;
mod texture_operation;

pub use basic_block::BasicBlock;
pub use function::IrFunction;
pub use instruction::{INSTRUCTION_COUNT, INSTRUCTION_MASK, Instruction};
pub use io_variable::IoVariable;
pub use ir_node::{CommentNode, IrNode, PhiNode, PhiSource};
pub use operand::{Operand, OperandType, Register, RegisterType, ir_consts, register_consts};
pub use operation::Operation;
pub use storage_kind::StorageKind;
pub use texture_flags::TextureFlags;
pub use texture_operation::{DEFAULT_CBUF_SLOT, TextureOperation};
