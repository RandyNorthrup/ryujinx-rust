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
    /// The raw 64-bit opcode word (low 64 bits on Ampere SM86/SM87).
    pub raw_op_code: u64,
    /// High 64-bit opcode word for 128-bit Ampere instructions (0 on Maxwell).
    pub raw_op_code_hi: u64,
    /// Whether this instruction was decoded from the 128-bit Ampere ISA.
    pub is_ampere: bool,
    /// The instruction name.
    pub name: InstName,
    /// Operand property flags.
    pub props: InstProps,
}

impl InstOp {
    /// Creates a new decoded Maxwell instruction.
    #[must_use]
    pub const fn new(address: u64, raw_op_code: u64, name: InstName, props: InstProps) -> Self {
        Self {
            address,
            raw_op_code,
            raw_op_code_hi: 0,
            is_ampere: false,
            name,
            props,
        }
    }

    /// Creates a new decoded 128-bit Ampere (SM86/SM87) instruction.
    #[must_use]
    pub const fn new_ampere(
        address: u64,
        lo: u64,
        hi: u64,
        name: InstName,
        props: InstProps,
    ) -> Self {
        Self {
            address,
            raw_op_code: lo,
            raw_op_code_hi: hi,
            is_ampere: true,
            name,
            props,
        }
    }

    /// Computes the absolute branch target address.
    ///
    /// On Maxwell, sign-extends bits 20..43 (24 bits) of the opcode and adds
    /// the result to the current instruction address plus 8.
    /// On Ampere, uses the signed word offset at bits 34..82 scaled by 4 plus
    /// the current instruction address plus 16.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    pub const fn get_absolute_address(&self) -> u64 {
        if self.is_ampere {
            let v: u128 = ((self.raw_op_code_hi as u128) << 64) | (self.raw_op_code as u128);
            let raw = ((v >> 34) & ((1u128 << 48) - 1)) as u64;
            let signed = ((raw << 16) as i64) >> 16;
            (self.address as i64)
                .wrapping_add(16)
                .wrapping_add(signed.wrapping_mul(4)) as u64
        } else {
            let raw_shifted = (self.raw_op_code >> 20) as i32;
            let sign_extended = (raw_shifted << 8) >> 8;
            (self.address as i64 + sign_extended as i64 + 8) as u64
        }
    }
}

impl Default for InstOp {
    fn default() -> Self {
        Self {
            address: 0,
            raw_op_code: 0,
            raw_op_code_hi: 0,
            is_ampere: false,
            name: InstName::Invalid,
            props: InstProps::NONE,
        }
    }
}
