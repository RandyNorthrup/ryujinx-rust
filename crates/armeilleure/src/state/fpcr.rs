// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Floating-point control register (FPCR) flags.

use bitflags::bitflags;

bitflags! {
    /// FPCR exception enable and control flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Fpcr: u32 {
        /// Invalid operation exception enable.
        const IOE = 1 << 8;
        /// Division by zero exception enable.
        const DZE = 1 << 9;
        /// Overflow exception enable.
        const OFE = 1 << 10;
        /// Underflow exception enable.
        const UFE = 1 << 11;
        /// Inexact exception enable.
        const IXE = 1 << 12;
        /// Input denormal exception enable.
        const IDE = 1 << 15;
        /// Rounding mode bit 0.
        const RMODE0 = 1 << 22;
        /// Rounding mode bit 1.
        const RMODE1 = 1 << 23;
        /// Flush-to-zero mode.
        const FZ = 1 << 24;
        /// Default NaN mode.
        const DN = 1 << 25;
        /// Alternative half-precision mode.
        const AHP = 1 << 26;

        /// Mask of all valid FPCR bits.
        const MASK = Self::AHP.bits() | Self::DN.bits() | Self::FZ.bits()
            | Self::RMODE1.bits() | Self::RMODE0.bits() | Self::IDE.bits()
            | Self::IXE.bits() | Self::UFE.bits() | Self::OFE.bits()
            | Self::DZE.bits() | Self::IOE.bits();
    }
}
