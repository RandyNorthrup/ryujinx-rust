// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Floating-point status register (FPSR) flags.

use bitflags::bitflags;

bitflags! {
    /// FPSR cumulative exception flags.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Fpsr: u32 {
        /// Invalid operation.
        const IOC = 1 << 0;
        /// Division by zero.
        const DZC = 1 << 1;
        /// Overflow.
        const OFC = 1 << 2;
        /// Underflow.
        const UFC = 1 << 3;
        /// Inexact.
        const IXC = 1 << 4;
        /// Input denormal.
        const IDC = 1 << 7;
        /// Cumulative saturation.
        const QC = 1 << 27;

        /// Mask of all valid FPSR bits.
        const MASK = Self::QC.bits() | Self::IDC.bits() | Self::IXC.bits()
            | Self::UFC.bits() | Self::OFC.bits() | Self::DZC.bits() | Self::IOC.bits();
    }
}
