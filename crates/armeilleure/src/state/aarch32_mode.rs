// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `AArch32` processor modes.

/// `AArch32` processor mode, encoded in CPSR bits `[4:0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Aarch32Mode {
    /// User mode.
    User = 0b1_0000,
    /// FIQ mode.
    Fiq = 0b1_0001,
    /// IRQ mode.
    Irq = 0b1_0010,
    /// Supervisor mode.
    Supervisor = 0b1_0011,
    /// Monitor mode.
    Monitor = 0b1_0110,
    /// Abort mode.
    Abort = 0b1_0111,
    /// Hypervisor mode.
    Hypervisor = 0b1_1010,
    /// Undefined mode.
    Undefined = 0b1_1011,
    /// System mode.
    System = 0b1_1111,
}
