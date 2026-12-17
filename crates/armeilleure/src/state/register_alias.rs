// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Register alias constants.
//!
//! Named aliases for physical register indices, including
//! `AArch32` banked registers and `AArch64` special registers.

/// Named register index aliases.
pub struct RegisterAlias;

impl RegisterAlias {
    // User/System mode registers (r8-r14).
    /// R8 (User/System mode).
    pub const R8_USR: i32 = 8;
    /// R9 (User/System mode).
    pub const R9_USR: i32 = 9;
    /// R10 (User/System mode).
    pub const R10_USR: i32 = 10;
    /// R11 (User/System mode).
    pub const R11_USR: i32 = 11;
    /// R12 (User/System mode).
    pub const R12_USR: i32 = 12;
    /// SP (User/System mode).
    pub const SP_USR: i32 = 13;
    /// LR (User/System mode).
    pub const LR_USR: i32 = 14;

    // Hypervisor mode.
    /// SP (Hypervisor mode).
    pub const SP_HYP: i32 = 15;

    // IRQ mode.
    /// LR (IRQ mode).
    pub const LR_IRQ: i32 = 16;
    /// SP (IRQ mode).
    pub const SP_IRQ: i32 = 17;

    // Supervisor mode.
    /// LR (Supervisor mode).
    pub const LR_SVC: i32 = 18;
    /// SP (Supervisor mode).
    pub const SP_SVC: i32 = 19;

    // Abort mode.
    /// LR (Abort mode).
    pub const LR_ABT: i32 = 20;
    /// SP (Abort mode).
    pub const SP_ABT: i32 = 21;

    // Undefined mode.
    /// LR (Undefined mode).
    pub const LR_UND: i32 = 22;
    /// SP (Undefined mode).
    pub const SP_UND: i32 = 23;

    // FIQ mode.
    /// R8 (FIQ mode).
    pub const R8_FIQ: i32 = 24;
    /// R9 (FIQ mode).
    pub const R9_FIQ: i32 = 25;
    /// R10 (FIQ mode).
    pub const R10_FIQ: i32 = 26;
    /// R11 (FIQ mode).
    pub const R11_FIQ: i32 = 27;
    /// R12 (FIQ mode).
    pub const R12_FIQ: i32 = 28;
    /// SP (FIQ mode).
    pub const SP_FIQ: i32 = 29;
    /// LR (FIQ mode).
    pub const LR_FIQ: i32 = 30;

    // AArch32 standard aliases.
    /// `AArch32` stack pointer (r13).
    pub const AARCH32_SP: i32 = 13;
    /// `AArch32` link register (r14).
    pub const AARCH32_LR: i32 = 14;
    /// `AArch32` program counter (r15).
    pub const AARCH32_PC: i32 = 15;

    // AArch64 standard aliases.
    /// Link register (x30).
    pub const LR: i32 = 30;
    /// Zero register / stack pointer (x31).
    pub const ZR: i32 = 31;
}
