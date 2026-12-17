// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 64-bit shift-right-immediate with optional rounding.

pub const extern "C" fn signed_shr_imm64(value: i64, round_const: i64, shift: i32) -> i64 {
    if round_const == 0 {
        if shift <= 63 {
            value >> shift
        } else {
            // shift == 64
            if value < 0 { -1 } else { 0 }
        }
    } else {
        // round_const == 1 << (shift - 1)
        if shift <= 63 {
            let add = value.wrapping_add(round_const);

            if (!value & (value ^ add)) < 0 {
                // Overflow: treat as unsigned shift.
                ((add as u64) >> shift) as i64
            } else {
                add >> shift
            }
        } else {
            // shift == 64
            0
        }
    }
}

pub const extern "C" fn unsigned_shr_imm64(value: u64, round_const: i64, shift: i32) -> u64 {
    if round_const == 0 {
        if shift <= 63 { value >> shift } else { 0 }
    } else {
        let add = value.wrapping_add(round_const as u64);

        if add < value && add < round_const as u64 {
            // Unsigned overflow.
            if shift <= 63 {
                (add >> shift) | (0x8000_0000_0000_0000u64 >> (shift - 1))
            } else {
                1
            }
        } else if shift <= 63 {
            add >> shift
        } else {
            0
        }
    }
}
