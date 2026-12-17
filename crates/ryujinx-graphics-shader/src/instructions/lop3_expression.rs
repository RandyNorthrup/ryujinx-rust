// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::similar_names
)]
//! LOP3 truth-table expression synthesis.
//!
//! Maxwell's LOP3 instruction encodes an arbitrary 3-input bitwise boolean
//! function as an 8-bit truth table. This module decomposes the truth table
//! into a minimal sequence of AND/OR/XOR/NOT operations.

use crate::ir::Operand;
use crate::translation::emitter_context::{self, EmitterContext};

/// Named truth-table patterns for 3-input boolean functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum TruthTable {
    False = 0x00,
    True = 0xFF,
    In = 0xF0,
    And2 = 0xC0,
    Or2 = 0xFC,
    Xor2 = 0x3C,
    And3 = 0x80,
    Or3 = 0xFE,
    XorAnd = 0x60,
    XorOr = 0xF6,
    OrAnd = 0xE0,
    AndOr = 0xF8,
    Onehot = 0x16,
    Majority = 0xE8,
    Gamble = 0x81,
    InverseGamble = 0x7E,
    Dot = 0x1A,
    Mux = 0xCA,
    AndXor = 0x78,
    OrXor = 0x1E,
    Xor3 = 0x96,
}

/// Synthesise the boolean expression described by the 8-bit truth table `imm`
/// applied to the three source operands.
///
/// Tries all 64 permutations (3 swaps x 3 complements) of the inputs to match
/// a known pattern. Returns `None` only for the zero truth table entry that
/// should never occur in practice.
#[must_use]
pub fn get_from_truth_table(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    src_c: Operand,
    imm: i32,
) -> Option<Operand> {
    for i in 0..0x40 {
        let mut curr_imm = imm as u8;
        let mut x = src_a;
        let mut y = src_b;
        let mut z = src_c;

        if (i & 0x01) != 0 {
            std::mem::swap(&mut x, &mut y);
            curr_imm = permute_table(curr_imm, 7, 6, 3, 2, 5, 4, 1, 0);
        }
        if (i & 0x02) != 0 {
            std::mem::swap(&mut x, &mut z);
            curr_imm = permute_table(curr_imm, 7, 3, 5, 1, 6, 2, 4, 0);
        }
        if (i & 0x04) != 0 {
            std::mem::swap(&mut y, &mut z);
            curr_imm = permute_table(curr_imm, 7, 5, 6, 4, 3, 1, 2, 0);
        }
        if (i & 0x08) != 0 {
            x = context.bitwise_not(x);
            curr_imm = permute_table(curr_imm, 3, 2, 1, 0, 7, 6, 5, 4);
        }
        if (i & 0x10) != 0 {
            y = context.bitwise_not(y);
            curr_imm = permute_table(curr_imm, 5, 4, 7, 6, 1, 0, 3, 2);
        }
        if (i & 0x20) != 0 {
            z = context.bitwise_not(z);
            curr_imm = permute_table(curr_imm, 6, 7, 4, 5, 2, 3, 0, 1);
        }

        if let Some(result) = get_expr(curr_imm, context, x, y, z) {
            return Some(result);
        }

        let inv_imm = !curr_imm;
        if let Some(result) = get_expr(inv_imm, context, x, y, z) {
            return Some(context.bitwise_not(result));
        }
    }

    None
}

/// Try to match the truth table against known patterns.
fn get_expr(
    imm: u8,
    context: &mut EmitterContext,
    x: Operand,
    y: Operand,
    z: Operand,
) -> Option<Operand> {
    // Match against the TruthTable enum values
    match imm {
        0x00 => Some(emitter_context::const_val(0)),  // False
        0xFF => Some(emitter_context::const_val(-1)), // True
        0xF0 => Some(x),                              // In (identity)
        0xC0 => Some(context.bitwise_and(x, y)),      // And2
        0xFC => Some(context.bitwise_or(x, y)),       // Or2
        0x3C => Some(context.bitwise_exclusive_or(x, y)), // Xor2
        0x80 => {
            // And3
            let yz = context.bitwise_and(y, z);
            Some(context.bitwise_and(x, yz))
        }
        0xFE => {
            // Or3
            let yz = context.bitwise_or(y, z);
            Some(context.bitwise_or(x, yz))
        }
        0x60 => {
            // XorAnd
            let yz = context.bitwise_exclusive_or(y, z);
            Some(context.bitwise_and(x, yz))
        }
        0xF6 => {
            // XorOr
            let yz = context.bitwise_exclusive_or(y, z);
            Some(context.bitwise_or(x, yz))
        }
        0xE0 => {
            // OrAnd
            let yz = context.bitwise_or(y, z);
            Some(context.bitwise_and(x, yz))
        }
        0xF8 => {
            // AndOr
            let yz = context.bitwise_and(y, z);
            Some(context.bitwise_or(x, yz))
        }
        0x16 => {
            // Onehot
            let xy_or = context.bitwise_or(x, y);
            let xy_and = context.bitwise_and(x, y);
            let z_or_and = context.bitwise_or(z, xy_and);
            Some(context.bitwise_exclusive_or(xy_or, z_or_and))
        }
        0xE8 => {
            // Majority
            let xy_or = context.bitwise_or(x, y);
            let xy_and = context.bitwise_and(x, y);
            let z_or_and = context.bitwise_or(z, xy_and);
            Some(context.bitwise_and(xy_or, z_or_and))
        }
        0x7E => {
            // InverseGamble
            let xy_xor = context.bitwise_exclusive_or(x, y);
            let xz_xor = context.bitwise_exclusive_or(x, z);
            Some(context.bitwise_or(xy_xor, xz_xor))
        }
        0x1A => {
            // Dot
            let not_y = context.bitwise_not(y);
            let not_y_or_z = context.bitwise_or(not_y, z);
            let xz_xor = context.bitwise_exclusive_or(x, z);
            Some(context.bitwise_and(xz_xor, not_y_or_z))
        }
        0xCA => {
            // Mux: x ? y : z
            let xy_and = context.bitwise_and(x, y);
            let not_x = context.bitwise_not(x);
            let not_x_z = context.bitwise_and(not_x, z);
            Some(context.bitwise_or(xy_and, not_x_z))
        }
        0x78 => {
            // AndXor
            let yz = context.bitwise_and(y, z);
            Some(context.bitwise_exclusive_or(x, yz))
        }
        0x1E => {
            // OrXor
            let yz = context.bitwise_or(y, z);
            Some(context.bitwise_exclusive_or(x, yz))
        }
        0x96 => {
            // Xor3
            let yz = context.bitwise_exclusive_or(y, z);
            Some(context.bitwise_exclusive_or(x, yz))
        }
        _ => None,
    }
}

/// Permute the bits of a truth table.
#[must_use]
const fn permute_table(
    imm: u8,
    bit7: u32,
    bit6: u32,
    bit5: u32,
    bit4: u32,
    bit3: u32,
    bit2: u32,
    bit1: u32,
    bit0: u32,
) -> u8 {
    let imm = imm as u32;
    let result = ((imm & 1) << bit0)
        | (((imm >> 1) & 1) << bit1)
        | (((imm >> 2) & 1) << bit2)
        | (((imm >> 3) & 1) << bit3)
        | (((imm >> 4) & 1) << bit4)
        | (((imm >> 5) & 1) << bit5)
        | (((imm >> 6) & 1) << bit6)
        | (((imm >> 7) & 1) << bit7);
    result as u8
}
