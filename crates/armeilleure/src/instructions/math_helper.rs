// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Math helper functions for JIT callbacks.
//!
//! These are `extern "C"` functions callable from JIT-compiled code.
//! They wrap standard math operations for f64 (`MathHelper`) and f32
//! (`MathHelperF`).

#![allow(dead_code)]

/// Midpoint rounding mode matching .NET's `MidpointRounding` enum.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MidpointRounding {
    ToEven = 0,
    AwayFromZero = 1,
    ToZero = 2,
    ToNegativeInfinity = 3,
    ToPositiveInfinity = 4,
}

// =========================================================================
// f64 helpers
// =========================================================================

pub const extern "C" fn math_abs(value: f64) -> f64 {
    value.abs()
}

pub extern "C" fn math_ceiling(value: f64) -> f64 {
    value.ceil()
}

pub extern "C" fn math_floor(value: f64) -> f64 {
    value.floor()
}

pub extern "C" fn math_round(value: f64, mode: i32) -> f64 {
    match mode {
        0 => round_half_to_even_f64(value),
        1 => round_half_away_from_zero_f64(value),
        2 => value.trunc(),
        3 => value.floor(),
        4 => value.ceil(),
        _ => round_half_to_even_f64(value),
    }
}

pub extern "C" fn math_truncate(value: f64) -> f64 {
    value.trunc()
}

// =========================================================================
// f32 helpers
// =========================================================================

pub const extern "C" fn math_abs_f(value: f32) -> f32 {
    value.abs()
}

pub extern "C" fn math_ceiling_f(value: f32) -> f32 {
    value.ceil()
}

pub extern "C" fn math_floor_f(value: f32) -> f32 {
    value.floor()
}

pub extern "C" fn math_round_f(value: f32, mode: i32) -> f32 {
    match mode {
        0 => round_half_to_even_f32(value),
        1 => round_half_away_from_zero_f32(value),
        2 => value.trunc(),
        3 => value.floor(),
        4 => value.ceil(),
        _ => round_half_to_even_f32(value),
    }
}

pub extern "C" fn math_truncate_f(value: f32) -> f32 {
    value.trunc()
}

// =========================================================================
// Floating-point compare (FCMP/FCMPE/FCCMP)
// =========================================================================

/// `AArch64` `FPCompare` for single precision: returns the 4-bit `NZCV` nibble
/// (`bit3 = N`, `bit2 = Z`, `bit1 = C`, `bit0 = V`), matching C#
/// `SoftFloat32.FPCompare`.
///
/// `signal_nans` only governs the `FPSR` `InvalidOp` exception flag (not
/// modelled here), so it does not change the returned `NZCV`.
pub extern "C" fn fp_compare_f32(value1: f32, value2: f32, signal_nans: i32) -> i32 {
    let _ = signal_nans;
    if value1.is_nan() || value2.is_nan() {
        0b0011
    } else if value1 == value2 {
        0b0110
    } else if value1 < value2 {
        0b1000
    } else {
        0b0010
    }
}

/// `AArch64` `FPCompare` for double precision (see [`fp_compare_f32`]).
pub extern "C" fn fp_compare_f64(value1: f64, value2: f64, signal_nans: i32) -> i32 {
    let _ = signal_nans;
    if value1.is_nan() || value2.is_nan() {
        0b0011
    } else if value1 == value2 {
        0b0110
    } else if value1 < value2 {
        0b1000
    } else {
        0b0010
    }
}

// =========================================================================
// Rounding helpers
// =========================================================================

fn round_half_to_even_f64(value: f64) -> f64 {
    // IEEE 754 "round half to even" (banker's rounding).
    let rounded = value.round();
    if (value - rounded).abs() == 0.5 {
        // Tie: pick the even integer.
        let truncated = value.trunc();
        if truncated % 2.0 == 0.0 {
            truncated
        } else {
            rounded
        }
    } else {
        rounded
    }
}

fn round_half_away_from_zero_f64(value: f64) -> f64 {
    value.round()
}

fn round_half_to_even_f32(value: f32) -> f32 {
    let rounded = value.round();
    if (value - rounded).abs() == 0.5 {
        let truncated = value.trunc();
        if truncated % 2.0 == 0.0 {
            truncated
        } else {
            rounded
        }
    } else {
        rounded
    }
}

fn round_half_away_from_zero_f32(value: f32) -> f32 {
    value.round()
}
