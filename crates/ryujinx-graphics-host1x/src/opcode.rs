// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host1x command stream opcodes.

/// Opcodes decoded from the upper 4 bits of each Host1x command word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OpCode {
    /// Set the current target device class.
    SetClass = 0,
    /// Incrementing register write burst.
    Incr = 1,
    /// Non-incrementing register write burst.
    NonIncr = 2,
    /// Masked register write.
    Mask = 3,
    /// Immediate 12-bit data write.
    Imm = 4,
    /// Restart command buffer execution.
    Restart = 5,
    /// Gather indirect command data.
    Gather = 6,
    /// Set stream ID.
    SetStrmId = 7,
    /// Set application ID.
    SetAppId = 8,
    /// Set payload.
    SetPyld = 9,
    /// Incrementing write (wide).
    IncrW = 10,
    /// Non-incrementing write (wide).
    NonIncrW = 11,
    /// Gather (wide).
    GatherW = 12,
    /// Restart (wide).
    RestartW = 13,
    /// Extended opcode.
    Extend = 14,
}

impl OpCode {
    /// Try to convert from 4-bit raw value.
    pub(crate) const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::SetClass),
            1 => Some(Self::Incr),
            2 => Some(Self::NonIncr),
            3 => Some(Self::Mask),
            4 => Some(Self::Imm),
            5 => Some(Self::Restart),
            6 => Some(Self::Gather),
            7 => Some(Self::SetStrmId),
            8 => Some(Self::SetAppId),
            9 => Some(Self::SetPyld),
            10 => Some(Self::IncrW),
            11 => Some(Self::NonIncrW),
            12 => Some(Self::GatherW),
            13 => Some(Self::RestartW),
            14 => Some(Self::Extend),
            _ => None,
        }
    }
}
