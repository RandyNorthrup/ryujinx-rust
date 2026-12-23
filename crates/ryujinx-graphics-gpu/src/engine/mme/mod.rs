// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU Macro ALU operation types.

mod fifo_word;
mod i_macro_ee;
/// High-level emulation (HLE) of NVN MME macros.
pub mod macro_hle;
pub mod macro_hle_table;
mod macro_interpreter;
pub mod macro_jit_context;
/// GPU macro program wrapper.
pub mod macro_program;
/// Turing/Ampere MMEv2 (96-bit VLIW) interpreter.
pub mod mme2_interpreter;
mod mme_shadow_scratch;

pub use fifo_word::FifoWord;
pub use i_macro_ee::IMacroEE;
pub use macro_hle_table::try_get_macro_hle_function;
pub use macro_interpreter::MacroInterpreter;
pub use macro_jit_context::MacroJitContext;
pub use macro_program::{Macro, MacroStartResult};
pub use mme_shadow_scratch::MmeShadowScratch;
pub use mme2_interpreter::{Mme2SharedState, Mme2Target, execute_mme2};

/// GPU Macro Arithmetic and Logic unit operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AluOperation {
    /// Use register ALU sub-operation.
    AluReg = 0,
    /// Add immediate value.
    AddImmediate = 1,
    /// Bitfield replace.
    BitfieldReplace = 2,
    /// Bitfield extract with logical shift left by immediate.
    BitfieldExtractLslImm = 3,
    /// Bitfield extract with logical shift left by register.
    BitfieldExtractLslReg = 4,
    /// Read immediate from method.
    ReadImmediate = 5,
}

/// GPU Macro ALU binary register-to-register operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AluRegOperation {
    /// Add.
    Add = 0,
    /// Add with carry.
    AddWithCarry = 1,
    /// Subtract.
    Subtract = 2,
    /// Subtract with borrow.
    SubtractWithBorrow = 3,
    /// Bitwise exclusive OR.
    BitwiseExclusiveOr = 8,
    /// Bitwise OR.
    BitwiseOr = 9,
    /// Bitwise AND.
    BitwiseAnd = 10,
    /// Bitwise AND NOT.
    BitwiseAndNot = 11,
    /// Bitwise NOT AND.
    BitwiseNotAnd = 12,
}

/// GPU Macro assignment operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AssignmentOperation {
    /// Ignore result and fetch next.
    IgnoreAndFetch = 0,
    /// Move result to destination.
    Move = 1,
    /// Move result and set method address.
    MoveAndSetMaddr = 2,
    /// Fetch and send to method.
    FetchAndSend = 3,
    /// Move and send to method.
    MoveAndSend = 4,
    /// Fetch and set method address.
    FetchAndSetMaddr = 5,
    /// Move, set method address, then fetch and send.
    MoveAndSetMaddrThenFetchAndSend = 6,
    /// Move, set method address, then send high bits.
    MoveAndSetMaddrThenSendHigh = 7,
}

/// Name of the high-level implementation of a Macro function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MacroHleFunctionName {
    /// No HLE function.
    None,
    /// Bind shader program.
    BindShaderProgram,
    /// Clear color target.
    ClearColor,
    /// Clear depth-stencil target.
    ClearDepthStencil,
    /// Ampere conditional render counter comparison (`slot=0x16`).
    ConditionalRenderCompare,
    /// Draw arrays instanced.
    DrawArraysInstanced,
    /// Draw elements.
    DrawElements,
    /// Draw elements instanced.
    DrawElementsInstanced,
    /// Draw elements indirect.
    DrawElementsIndirect,
    /// Multi draw elements indirect count.
    MultiDrawElementsIndirectCount,
    /// Ampere NVN2 no-op marker macro (`slot=0x46`).
    NoOp,
    /// Ampere NVN2 `SetComputeIndirectGrid` (`slot=0x3a`): stores 3 grid
    /// dimensions `(x, y, z)` from a 12-byte indirect buffer into MME2 DRAM
    /// `0x20..=0x22` with `SkipFlush(1)` to unlock GPU-driven `vkCmdDispatchIndirect`.
    SetComputeIndirectGrid,
    /// Update blend state.
    UpdateBlendState,
    /// Update color masks.
    UpdateColorMasks,
    /// Update uniform buffer state.
    UpdateUniformBufferState,
    /// Update uniform buffer state (CBU variant).
    UpdateUniformBufferStateCbu,
    /// Update uniform buffer state (CBU v2 variant).
    UpdateUniformBufferStateCbuV2,
}
