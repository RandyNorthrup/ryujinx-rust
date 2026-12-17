// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Combined floating-point status/control register (FPSCR) for `AArch32`.

use super::{Fpcr, Fpsr};
use bitflags::bitflags;

bitflags! {
    /// FPSCR flags (AArch32 combined FPSR + FPCR).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Fpscr: u32 {
        /// Overflow condition flag.
        const V = 1 << 28;
        /// Carry condition flag.
        const C = 1 << 29;
        /// Zero condition flag.
        const Z = 1 << 30;
        /// Negative condition flag.
        const N = 1 << 31;

        /// Mask of all valid FPSCR bits (NZCV | FPSR | FPCR).
        const MASK = Self::N.bits() | Self::Z.bits() | Self::C.bits() | Self::V.bits()
            | Fpsr::MASK.bits() | Fpcr::MASK.bits();
    }
}
