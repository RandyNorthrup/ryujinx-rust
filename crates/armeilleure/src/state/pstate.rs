// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM processor state flags (PSTATE).

/// Processor state flag bit positions.
///
/// Each variant represents the bit index of a processor state flag
/// in the PSTATE register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
#[allow(clippy::enum_variant_names)]
pub enum PState {
    /// Thumb execution state flag (bit 5).
    TFlag = 5,
    /// Endianness flag (bit 9).
    EFlag = 9,
    /// Greater-than-or-equal flag 0 (bit 16).
    Ge0Flag = 16,
    /// Greater-than-or-equal flag 1 (bit 17).
    Ge1Flag = 17,
    /// Greater-than-or-equal flag 2 (bit 18).
    Ge2Flag = 18,
    /// Greater-than-or-equal flag 3 (bit 19).
    Ge3Flag = 19,
    /// Saturation flag (bit 27).
    QFlag = 27,
    /// Overflow flag (bit 28).
    VFlag = 28,
    /// Carry flag (bit 29).
    CFlag = 29,
    /// Zero flag (bit 30).
    ZFlag = 30,
    /// Negative flag (bit 31).
    NFlag = 31,
}
