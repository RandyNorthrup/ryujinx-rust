// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Floating-point exception types.

/// Types of floating-point exceptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FpException {
    /// Invalid operation.
    InvalidOp = 0,
    /// Division by zero.
    DivideByZero = 1,
    /// Overflow.
    Overflow = 2,
    /// Underflow.
    Underflow = 3,
    /// Inexact result.
    Inexact = 4,
    /// Input denormal.
    InputDenorm = 7,
}
