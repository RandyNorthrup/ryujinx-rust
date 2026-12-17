// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sink update parameters. Port of C# `SinkInParameter` (and the `SinkType`
//! enum).
//!
//! A sink is the terminal node of the renderer graph: it routes a mix's buffers
//! to a hardware device or a guest circular buffer. Each `RequestUpdate` carries
//! one of these per sink, with 288 bytes of type-specific data.

use super::read_i32;

/// The type of a sink. Mirrors C# `Common/SinkType` (a `byte` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SinkType {
    /// No sink.
    #[default]
    Invalid,
    /// A hardware audio device.
    Device,
    /// A guest circular buffer.
    CircularBuffer,
}

impl SinkType {
    /// Parses the wire byte, or `None` if it is not a known sink type.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Invalid),
            1 => Some(Self::Device),
            2 => Some(Self::CircularBuffer),
            _ => None,
        }
    }

    /// The wire byte for this sink type.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Invalid => 0,
            Self::Device => 1,
            Self::CircularBuffer => 2,
        }
    }
}

/// The size of a sink's type-specific data block.
const SPECIFIC_DATA_SIZE: usize = 0x120;
/// The constant magic stored in the reserved `u16` at offset 2.
const SINK_MAGIC: u16 = 0xCAFE;

/// Per-sink input for a `RequestUpdate`. Mirrors C# `SinkInParameter`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SinkInParameter {
    /// The sink type.
    pub sink_type: SinkType,
    /// Whether the sink is used.
    pub is_used: bool,
    /// The node id of the sink.
    pub node_id: i32,
    /// Type-specific parameter data (parsed by the per-type sink parameter).
    pub specific_data: [u8; SPECIFIC_DATA_SIZE],
}

impl Default for SinkInParameter {
    fn default() -> Self {
        Self {
            sink_type: SinkType::Invalid,
            is_used: false,
            node_id: 0,
            specific_data: [0; SPECIFIC_DATA_SIZE],
        }
    }
}

impl SinkInParameter {
    /// The packed wire size of the parameter, in bytes.
    pub const SIZE: usize = 320;

    /// Parses the parameter from its packed wire bytes, or `None` if too short
    /// or the sink type is unknown.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        let mut specific_data = [0u8; SPECIFIC_DATA_SIZE];
        specific_data.copy_from_slice(bytes.get(32..32 + SPECIFIC_DATA_SIZE)?);
        Some(Self {
            sink_type: SinkType::from_u8(bytes[0])?,
            is_used: bytes[1] != 0,
            // bytes 2..4 are the constant magic; bytes 8..32 are reserved.
            node_id: read_i32(bytes, 4)?,
            specific_data,
        })
    }

    /// Serialises the parameter back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0] = self.sink_type.to_u8();
        bytes[1] = u8::from(self.is_used);
        bytes[2..4].copy_from_slice(&SINK_MAGIC.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.node_id.to_le_bytes());
        // bytes 8..32 reserved.
        bytes[32..32 + SPECIFIC_DATA_SIZE].copy_from_slice(&self.specific_data);
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{SINK_MAGIC, SinkInParameter, SinkType};

    #[test]
    fn sink_type_round_trips() {
        for value in 0..=2u8 {
            assert_eq!(SinkType::from_u8(value).unwrap().to_u8(), value);
        }
        assert_eq!(SinkType::from_u8(3), None);
    }

    #[test]
    fn size_round_trip_and_offsets() {
        assert_eq!(SinkInParameter::SIZE, 320);
        let mut specific_data = [0u8; 0x120];
        specific_data[0] = 0x33;
        specific_data[287] = 0x44;
        let param = SinkInParameter {
            sink_type: SinkType::CircularBuffer,
            is_used: true,
            node_id: 7,
            specific_data,
        };
        assert_eq!(
            SinkInParameter::from_bytes(&param.to_bytes()),
            Some(param.clone())
        );
        // The constant magic is written.
        assert_eq!(&param.to_bytes()[2..4], &SINK_MAGIC.to_le_bytes());

        let mut bytes = [0u8; 320];
        bytes[0] = 1; // Device
        bytes[1] = 1; // is_used
        bytes[4..8].copy_from_slice(&7i32.to_le_bytes());
        let parsed = SinkInParameter::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.sink_type, SinkType::Device);
        assert!(parsed.is_used);
        assert_eq!(parsed.node_id, 7);
    }

    #[test]
    fn rejects_short_and_unknown() {
        assert_eq!(SinkInParameter::from_bytes(&[0u8; 319]), None);
        let mut bytes = [0u8; 320];
        bytes[0] = 9; // unknown sink type
        assert_eq!(SinkInParameter::from_bytes(&bytes), None);
    }
}
