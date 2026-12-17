// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Effect update parameters. Port of C# `EffectInParameterVersion1`/`2`
//! (identical wire layout), `EffectOutStatusVersion1`, and the `EffectType`/
//! `EffectState` enums.
//!
//! Each `RequestUpdate` carries one in-parameter per effect (its type, target
//! mix, processing order, work buffer, and 160 bytes of type-specific data that
//! the per-type effect parameter parses) and the server replies with one
//! out-status (the effect's enabled/disabled state).

use super::{read_i32, read_u32, read_u64};

/// The type of an effect. Mirrors C# `Common/EffectType` (a `byte` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EffectType {
    /// No effect.
    #[default]
    Invalid,
    /// Additional mixing capability.
    BufferMix,
    /// A custom user effect via auxiliary buffers.
    AuxiliaryBuffer,
    /// A delay.
    Delay,
    /// A reverb preset.
    Reverb,
    /// A 3D reverb preset.
    Reverb3d,
    /// A biquad filter.
    BiquadFilter,
    /// A look-ahead limiter.
    Limiter,
    /// A capture buffer (via auxiliary buffers; REV10).
    CaptureBuffer,
    /// A dynamics compressor (REV11).
    Compressor,
}

impl EffectType {
    /// Parses the wire byte, or `None` if it is not a known effect type.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Invalid),
            1 => Some(Self::BufferMix),
            2 => Some(Self::AuxiliaryBuffer),
            3 => Some(Self::Delay),
            4 => Some(Self::Reverb),
            5 => Some(Self::Reverb3d),
            6 => Some(Self::BiquadFilter),
            7 => Some(Self::Limiter),
            8 => Some(Self::CaptureBuffer),
            9 => Some(Self::Compressor),
            _ => None,
        }
    }

    /// The wire byte for this effect type.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Invalid => 0,
            Self::BufferMix => 1,
            Self::AuxiliaryBuffer => 2,
            Self::Delay => 3,
            Self::Reverb => 4,
            Self::Reverb3d => 5,
            Self::BiquadFilter => 6,
            Self::Limiter => 7,
            Self::CaptureBuffer => 8,
            Self::Compressor => 9,
        }
    }
}

/// The server-side state of an effect. Mirrors C# `Parameter/EffectState`
/// (a `byte` enum: only `Enabled = 3` / `Disabled = 4` are defined).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectState {
    /// The effect is enabled.
    Enabled,
    /// The effect is disabled.
    Disabled,
}

impl EffectState {
    /// Parses the wire byte, or `None` if it is not a known state.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            3 => Some(Self::Enabled),
            4 => Some(Self::Disabled),
            _ => None,
        }
    }

    /// The wire byte for this state.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Enabled => 3,
            Self::Disabled => 4,
        }
    }
}

/// The size of an effect's type-specific data block.
const SPECIFIC_DATA_SIZE: usize = 0xA0;

/// Per-effect input for a `RequestUpdate`. Mirrors C#
/// `EffectInParameterVersion1`/`2` (identical 192-byte layout).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectInParameter {
    /// The effect type.
    pub effect_type: EffectType,
    /// Whether the effect is new this update.
    pub is_new: bool,
    /// Whether the effect must be active.
    pub is_enabled: bool,
    /// The target mix id.
    pub mix_id: i32,
    /// Address of the effect's processing work buffer.
    pub buffer_base: u64,
    /// Size of the effect's processing work buffer.
    pub buffer_size: u64,
    /// Position of the effect in the processing order.
    pub processing_order: u32,
    /// Type-specific parameter data (parsed by the per-type effect parameter).
    pub specific_data: [u8; SPECIFIC_DATA_SIZE],
}

impl Default for EffectInParameter {
    fn default() -> Self {
        Self {
            effect_type: EffectType::Invalid,
            is_new: false,
            is_enabled: false,
            mix_id: 0,
            buffer_base: 0,
            buffer_size: 0,
            processing_order: 0,
            specific_data: [0; SPECIFIC_DATA_SIZE],
        }
    }
}

impl EffectInParameter {
    /// The packed wire size of the parameter, in bytes.
    pub const SIZE: usize = 192;

    /// Parses the parameter from its packed little-endian wire bytes, or `None`
    /// if the buffer is too short or the effect type is unknown.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        let mut specific_data = [0u8; SPECIFIC_DATA_SIZE];
        specific_data.copy_from_slice(bytes.get(32..32 + SPECIFIC_DATA_SIZE)?);
        Some(Self {
            effect_type: EffectType::from_u8(bytes[0])?,
            is_new: bytes[1] != 0,
            is_enabled: bytes[2] != 0,
            // byte 3 is reserved.
            mix_id: read_i32(bytes, 4)?,
            buffer_base: read_u64(bytes, 8)?,
            buffer_size: read_u64(bytes, 16)?,
            processing_order: read_u32(bytes, 24)?,
            // bytes 28..32 are reserved.
            specific_data,
        })
    }

    /// Serialises the parameter back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0] = self.effect_type.to_u8();
        bytes[1] = u8::from(self.is_new);
        bytes[2] = u8::from(self.is_enabled);
        // byte 3 reserved.
        bytes[4..8].copy_from_slice(&self.mix_id.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.buffer_base.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.buffer_size.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.processing_order.to_le_bytes());
        // bytes 28..32 reserved.
        bytes[32..32 + SPECIFIC_DATA_SIZE].copy_from_slice(&self.specific_data);
        bytes
    }
}

/// Per-effect output for a `RequestUpdate`: the effect's resulting state.
/// Mirrors C# `EffectOutStatusVersion1`/`2` (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectOutStatus {
    /// The current effect state.
    pub state: EffectState,
}

impl EffectOutStatus {
    /// The packed wire size of the version-1 status, in bytes (incl. 15 reserved).
    pub const SIZE: usize = 16;
    /// The packed wire size of `EffectOutStatusVersion2` (REV9+), in bytes
    /// (16-byte status + `0x80`-byte `EffectResultState`).
    pub const SIZE_V2: usize = 0x90;

    /// Parses the status from its packed wire bytes, or `None` if too short or
    /// the state byte is unknown.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            state: EffectState::from_u8(bytes[0])?,
        })
    }

    /// Serialises the status back to its version-1 packed wire bytes (16 bytes).
    #[must_use]
    pub const fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0] = self.state.to_u8();
        bytes
    }

    /// Serialises the status back to `EffectOutStatusVersion2` packed wire
    /// bytes (`0x90` bytes, with zeroed `EffectResultState`).
    #[must_use]
    pub const fn to_bytes_v2(self) -> [u8; Self::SIZE_V2] {
        let mut bytes = [0u8; Self::SIZE_V2];
        bytes[0] = self.state.to_u8();
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{EffectInParameter, EffectOutStatus, EffectState, EffectType};

    #[test]
    fn effect_type_round_trips() {
        for value in 0..=9u8 {
            assert_eq!(EffectType::from_u8(value).unwrap().to_u8(), value);
        }
        assert_eq!(EffectType::from_u8(8), Some(EffectType::CaptureBuffer));
        assert_eq!(EffectType::from_u8(9), Some(EffectType::Compressor));
        assert_eq!(EffectType::from_u8(10), None);
    }

    #[test]
    fn effect_state_round_trips() {
        assert_eq!(EffectState::from_u8(3), Some(EffectState::Enabled));
        assert_eq!(EffectState::from_u8(4), Some(EffectState::Disabled));
        assert_eq!(EffectState::from_u8(0), None);
        assert_eq!(EffectState::Enabled.to_u8(), 3);
    }

    #[test]
    fn in_parameter_size_round_trip_and_offsets() {
        assert_eq!(EffectInParameter::SIZE, 192);
        let mut specific_data = [0u8; 0xA0];
        specific_data[0] = 0x11;
        specific_data[159] = 0x22;
        let param = EffectInParameter {
            effect_type: EffectType::Reverb,
            is_new: true,
            is_enabled: true,
            mix_id: 5,
            buffer_base: 0x1000,
            buffer_size: 0x2000,
            processing_order: 3,
            specific_data,
        };
        assert_eq!(
            EffectInParameter::from_bytes(&param.to_bytes()),
            Some(param)
        );

        let mut bytes = [0u8; 192];
        bytes[0] = 4; // Reverb
        bytes[4..8].copy_from_slice(&5i32.to_le_bytes());
        bytes[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        let parsed = EffectInParameter::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.effect_type, EffectType::Reverb);
        assert_eq!(parsed.mix_id, 5);
        assert_eq!(parsed.buffer_base, 0x1000);
    }

    #[test]
    fn out_status_round_trip() {
        assert_eq!(EffectOutStatus::SIZE, 16);
        assert_eq!(EffectOutStatus::SIZE_V2, 0x90);
        let status = EffectOutStatus {
            state: EffectState::Enabled,
        };
        assert_eq!(
            EffectOutStatus::from_bytes(&status.to_bytes()),
            Some(status)
        );
        let v2 = status.to_bytes_v2();
        assert_eq!(v2.len(), 0x90);
        assert_eq!(EffectOutStatus::from_bytes(&v2), Some(status));
    }

    #[test]
    fn rejects_short_and_unknown() {
        assert_eq!(EffectInParameter::from_bytes(&[0u8; 191]), None);
        assert_eq!(EffectOutStatus::from_bytes(&[0u8; 15]), None);
        let mut bytes = [0u8; 192];
        bytes[0] = 10; // unknown effect type
        assert_eq!(EffectInParameter::from_bytes(&bytes), None);
    }
}
