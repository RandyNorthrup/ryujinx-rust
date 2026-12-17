// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Floating-point state flags (FPSR/FPCR bit positions).

/// Floating-point state flag bit positions.
///
/// Covers both FPSR (status) and FPCR (control) register bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
#[allow(clippy::enum_variant_names)]
pub enum FpState {
    // FPSR flags.
    /// Invalid operation cumulative exception (bit 0).
    IocFlag = 0,
    /// Division by zero cumulative exception (bit 1).
    DzcFlag = 1,
    /// Overflow cumulative exception (bit 2).
    OfcFlag = 2,
    /// Underflow cumulative exception (bit 3).
    UfcFlag = 3,
    /// Inexact cumulative exception (bit 4).
    IxcFlag = 4,
    /// Input denormal cumulative exception (bit 7).
    IdcFlag = 7,
    /// Cumulative saturation (QC) flag (bit 27).
    QcFlag = 27,
    /// FP overflow flag (bit 28).
    VFlag = 28,
    /// FP carry flag (bit 29).
    CFlag = 29,
    /// FP zero flag (bit 30).
    ZFlag = 30,
    /// FP negative flag (bit 31).
    NFlag = 31,

    // FPCR flags.
    /// Invalid operation exception enable (bit 8).
    IoeFlag = 8,
    /// Division by zero exception enable (bit 9).
    DzeFlag = 9,
    /// Overflow exception enable (bit 10).
    OfeFlag = 10,
    /// Underflow exception enable (bit 11).
    UfeFlag = 11,
    /// Inexact exception enable (bit 12).
    IxeFlag = 12,
    /// Input denormal exception enable (bit 15).
    IdeFlag = 15,
    /// Rounding mode bit 0 (bit 22).
    RMode0Flag = 22,
    /// Rounding mode bit 1 (bit 23).
    RMode1Flag = 23,
    /// Flush-to-zero mode (bit 24).
    FzFlag = 24,
    /// Default NaN mode (bit 25).
    DnFlag = 25,
    /// Alternative half-precision mode (bit 26).
    AhpFlag = 26,
}
