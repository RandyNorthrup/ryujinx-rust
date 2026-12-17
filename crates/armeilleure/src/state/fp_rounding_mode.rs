// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Floating-point rounding modes.

/// Rounding mode for floating-point operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FpRoundingMode {
    /// Round to nearest, ties to even.
    ToNearest = 0,
    /// Round towards positive infinity.
    TowardsPlusInfinity = 1,
    /// Round towards negative infinity.
    TowardsMinusInfinity = 2,
    /// Round towards zero.
    TowardsZero = 3,
    /// Round to nearest, ties away from zero.
    ToNearestAway = 4,
}
