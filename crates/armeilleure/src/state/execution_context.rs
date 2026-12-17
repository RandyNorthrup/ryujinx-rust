// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Minimal execution context providing FPCR/FPSR access for soft-float.
//!
//! The full `ExecutionContext` (with `NativeContext`, counters, memory, etc.)
//! will be ported with the translation layer.  This lightweight version
//! carries only what `SoftFloat*` needs at runtime.

#![allow(dead_code)]

use super::fp_rounding_mode::FpRoundingMode;
use super::fpcr::Fpcr;
use super::fpsr::Fpsr;

/// Lightweight execution context for soft-float operations.
#[derive(Debug, Clone)]
pub struct ExecutionContext {
    /// Floating-point control register.
    pub fpcr: Fpcr,
    /// Floating-point status register.
    pub fpsr: Fpsr,
    /// Whether the context is executing `AArch32` code.
    pub is_aarch32: bool,
}

impl ExecutionContext {
    /// Create a new execution context with default (empty) FPCR/FPSR.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            fpcr: Fpcr::empty(),
            fpsr: Fpsr::empty(),
            is_aarch32: false,
        }
    }

    /// Extract the rounding mode from FPCR bits 22-23.
    #[must_use]
    pub fn rounding_mode(&self) -> FpRoundingMode {
        const RMODE_SHIFT: u32 = 22;
        let rm = (self.fpcr.bits() >> RMODE_SHIFT) & 3;
        match rm {
            0 => FpRoundingMode::ToNearest,
            1 => FpRoundingMode::TowardsPlusInfinity,
            2 => FpRoundingMode::TowardsMinusInfinity,
            3 => FpRoundingMode::TowardsZero,
            _ => unreachable!(),
        }
    }
}

impl Default for ExecutionContext {
    fn default() -> Self {
        Self::new()
    }
}
