// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM execution mode.

/// The current execution mode of the processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExecutionMode {
    /// `AArch32` ARM mode.
    Aarch32Arm = 0,
    /// `AArch32` Thumb mode.
    Aarch32Thumb = 1,
    /// `AArch64` mode.
    Aarch64 = 2,
}
