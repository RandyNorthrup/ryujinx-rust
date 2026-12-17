// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Instruction property flags describing operand layout.

use bitflags::bitflags;

bitflags! {
    /// Flags describing the operand layout of an instruction encoding.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct InstProps: u16 {
        /// No properties.
        const NONE = 0;
        /// Has destination register (bits 0..7).
        const RD = 1 << 0;
        /// Has second destination register (bits 28..35).
        const RD2 = 1 << 1;
        /// Has source A register (bits 8..15).
        const RA = 1 << 2;
        /// Has source B register (bits 20..27).
        const RB = 1 << 3;
        /// Has source B2 register.
        const RB2 = 1 << 4;
        /// Has immediate B operand.
        const IB = 1 << 5;
        /// Has source C register (bits 39..46).
        const RC = 1 << 6;
        /// Predicate destination variant 1.
        const PD = 1 << 7;
        /// Predicate destination variant 2 (low).
        const LPD = 2 << 7;
        /// Predicate destination variant 3 (secondary).
        const SPD = 3 << 7;
        /// Predicate destination variant 4 (tertiary).
        const TPD = 4 << 7;
        /// Predicate destination variant 5 (video).
        const VPD = 5 << 7;
        /// Mask for predicate destination field.
        const PD_MASK = 7 << 7;
        /// Has negated predicate destination.
        const PDN = 1 << 10;
        /// Has source predicate.
        const PS = 1 << 11;
        /// Texture instruction (non-bindless).
        const TEX = 1 << 12;
        /// Bindless texture instruction.
        const TEX_B = 1 << 13;
        /// Branch instruction.
        const BRA = 1 << 14;
        /// Not predicated.
        const NO_PRED = 1 << 15;
    }
}
