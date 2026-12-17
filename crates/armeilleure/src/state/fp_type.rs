// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Floating-point value classification.

/// Classification of a floating-point value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FpType {
    /// Non-zero finite number.
    Nonzero,
    /// Positive or negative zero.
    Zero,
    /// Positive or negative infinity.
    Infinity,
    /// Quiet NaN.
    QNaN,
    /// Signaling NaN.
    SNaN,
}
