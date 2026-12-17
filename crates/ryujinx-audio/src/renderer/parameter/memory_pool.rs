// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory-pool update parameters. Port of C# `MemoryPoolInParameter` /
//! `MemoryPoolOutStatus` (and the `Common/MemoryPoolUserState` enum).
//!
//! A memory pool maps a guest CPU address range so the DSP can read its sample
//! data. Each `RequestUpdate` carries one [`MemoryPoolInParameter`] per pool
//! (the guest's desired attach/detach state) and the server replies with one
//! [`MemoryPoolOutStatus`] per pool (the resulting server-side state).

use super::{read_u32, read_u64};

/// The state of a memory pool. Mirrors C# `Common/MemoryPoolUserState`
/// (a `uint` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryPoolUserState {
    /// Invalid state.
    #[default]
    Invalid,
    /// New (client side only).
    New,
    /// The user asked to detach the pool from the DSP.
    RequestDetach,
    /// Detached from the DSP.
    Detached,
    /// The user asked to attach the pool to the DSP.
    RequestAttach,
    /// Attached to the DSP.
    Attached,
    /// Released (client side only).
    Released,
}

impl MemoryPoolUserState {
    /// Parses the wire value, or `None` if it is not a known state.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Invalid),
            1 => Some(Self::New),
            2 => Some(Self::RequestDetach),
            3 => Some(Self::Detached),
            4 => Some(Self::RequestAttach),
            5 => Some(Self::Attached),
            6 => Some(Self::Released),
            _ => None,
        }
    }

    /// The wire value for this state.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::Invalid => 0,
            Self::New => 1,
            Self::RequestDetach => 2,
            Self::Detached => 3,
            Self::RequestAttach => 4,
            Self::Attached => 5,
            Self::Released => 6,
        }
    }
}

/// Per-pool input for a `RequestUpdate`: the guest's desired state for a memory
/// pool mapping a CPU address range. Mirrors C# `MemoryPoolInParameter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryPoolInParameter {
    /// The guest CPU address the pool maps.
    pub cpu_address: u64,
    /// The size of the mapping, in bytes.
    pub size: u64,
    /// The state the guest wants the pool to be in.
    pub state: MemoryPoolUserState,
}

impl MemoryPoolInParameter {
    /// The packed wire size of the parameter, in bytes (incl. 12 reserved).
    pub const SIZE: usize = 32;

    /// Parses the parameter from its packed little-endian wire bytes, or `None`
    /// if the buffer is too short or the state is unknown.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            cpu_address: read_u64(bytes, 0)?,
            size: read_u64(bytes, 8)?,
            state: MemoryPoolUserState::from_u32(read_u32(bytes, 16)?)?,
            // bytes 20..32 are reserved.
        })
    }

    /// Serialises the parameter back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..8].copy_from_slice(&self.cpu_address.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.size.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.state.to_u32().to_le_bytes());
        // bytes 20..32 stay reserved (0).
        bytes
    }
}

/// Per-pool output for a `RequestUpdate`: the resulting server-side state of a
/// memory pool. Mirrors C# `MemoryPoolOutStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryPoolOutStatus {
    /// The current server-side pool state.
    pub state: MemoryPoolUserState,
}

impl MemoryPoolOutStatus {
    /// The packed wire size of the status, in bytes (incl. 12 reserved).
    pub const SIZE: usize = 16;

    /// Parses the status from its packed little-endian wire bytes, or `None` if
    /// the buffer is too short or the state is unknown.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            state: MemoryPoolUserState::from_u32(read_u32(bytes, 0)?)?,
            // bytes 4..16 are reserved.
        })
    }

    /// Serialises the status back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..4].copy_from_slice(&self.state.to_u32().to_le_bytes());
        // bytes 4..16 stay reserved (0).
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{MemoryPoolInParameter, MemoryPoolOutStatus, MemoryPoolUserState};

    #[test]
    fn user_state_round_trips_all_values() {
        for value in 0..=6u32 {
            let state = MemoryPoolUserState::from_u32(value).unwrap();
            assert_eq!(state.to_u32(), value);
        }
        assert_eq!(MemoryPoolUserState::from_u32(7), None);
    }

    #[test]
    fn in_parameter_size_and_round_trip() {
        assert_eq!(MemoryPoolInParameter::SIZE, 32);
        let param = MemoryPoolInParameter {
            cpu_address: 0x1234_5678_9abc_def0,
            size: 0x10_0000,
            state: MemoryPoolUserState::RequestAttach,
        };
        assert_eq!(
            MemoryPoolInParameter::from_bytes(&param.to_bytes()),
            Some(param)
        );
    }

    #[test]
    fn in_parameter_parses_known_offsets() {
        let mut bytes = [0u8; 32];
        bytes[0..8].copy_from_slice(&0xdead_beefu64.to_le_bytes()); // cpu_address
        bytes[8..16].copy_from_slice(&4096u64.to_le_bytes()); // size
        bytes[16..20].copy_from_slice(&5u32.to_le_bytes()); // state = Attached
        let param = MemoryPoolInParameter::from_bytes(&bytes).unwrap();
        assert_eq!(param.cpu_address, 0xdead_beef);
        assert_eq!(param.size, 4096);
        assert_eq!(param.state, MemoryPoolUserState::Attached);
    }

    #[test]
    fn in_parameter_rejects_short_buffer_and_unknown_state() {
        assert_eq!(MemoryPoolInParameter::from_bytes(&[0u8; 31]), None);
        let mut bytes = [0u8; 32];
        bytes[16..20].copy_from_slice(&9u32.to_le_bytes()); // unknown state
        assert_eq!(MemoryPoolInParameter::from_bytes(&bytes), None);
    }

    #[test]
    fn out_status_size_and_round_trip() {
        assert_eq!(MemoryPoolOutStatus::SIZE, 16);
        let status = MemoryPoolOutStatus {
            state: MemoryPoolUserState::Detached,
        };
        assert_eq!(
            MemoryPoolOutStatus::from_bytes(&status.to_bytes()),
            Some(status)
        );
        assert_eq!(MemoryPoolOutStatus::from_bytes(&[0u8; 15]), None);
    }
}
