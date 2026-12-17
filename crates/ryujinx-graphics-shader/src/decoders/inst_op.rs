// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Decoded GPU instruction operation.

use super::inst_name::InstName;
use super::inst_props::InstProps;

/// A decoded GPU instruction operation.
#[derive(Debug, Clone, Copy)]
pub struct InstOp {
    /// Address of the instruction in the shader binary.
    pub address: u64,
    /// The raw 64-bit opcode word.
    pub raw_op_code: u64,
    /// The instruction name.
    pub name: InstName,
    /// Operand property flags.
    pub props: InstProps,
}

impl InstOp {
    /// Creates a new decoded instruction.
    #[must_use]
    pub const fn new(address: u64, raw_op_code: u64, name: InstName, props: InstProps) -> Self {
        Self {
            address,
            raw_op_code,
            name,
            props,
        }
    }

    /// Computes the absolute branch target address.
    ///
    /// Sign-extends bits 20..43 (24 bits) of the opcode and adds the result
    /// to the current instruction address plus 8.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    pub const fn get_absolute_address(&self) -> u64 {
        let raw_shifted = (self.raw_op_code >> 20) as i32;
        let sign_extended = (raw_shifted << 8) >> 8;
        (self.address as i64 + sign_extended as i64 + 8) as u64
    }
}

impl Default for InstOp {
    fn default() -> Self {
        Self {
            address: 0,
            raw_op_code: 0,
            name: InstName::Invalid,
            props: InstProps::NONE,
        }
    }
}
