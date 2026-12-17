// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Voice-channel-resource update parameters. Port of C#
//! `VoiceChannelResourceInParameter`.
//!
//! Each voice channel has a resource carrying its per-mix-buffer output volumes.
//! A `RequestUpdate` carries one of these per voice channel resource.

use super::{read_f32, read_u32};

/// The number of mix-volume entries (C# `Array24<float>`, i.e.
/// `Constants.MixBufferCountMax`).
const MIX_COUNT: usize = 24;
/// Byte offset of the mix-volume array within the packed parameter.
const MIX_OFFSET: usize = 4;

/// Per-voice-channel input for a `RequestUpdate`. Mirrors C#
/// `VoiceChannelResourceInParameter`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VoiceChannelResourceInParameter {
    /// The id of the voice channel resource.
    pub id: u32,
    /// The per-mix-buffer output volumes for this channel.
    pub mix: [f32; MIX_COUNT],
    /// Whether the resource is used.
    pub is_used: bool,
}

impl VoiceChannelResourceInParameter {
    /// The packed wire size of the parameter, in bytes (incl. trailing padding).
    pub const SIZE: usize = 0x70;

    /// Parses the parameter from its packed little-endian wire bytes, or `None`
    /// if the buffer is too short.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        let mut mix = [0.0f32; MIX_COUNT];
        for (i, slot) in mix.iter_mut().enumerate() {
            *slot = read_f32(bytes, MIX_OFFSET + i * 4)?;
        }
        Some(Self {
            id: read_u32(bytes, 0)?,
            mix,
            is_used: bytes[100] != 0,
            // bytes 101..112 are padding.
        })
    }

    /// Serialises the parameter back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..4].copy_from_slice(&self.id.to_le_bytes());
        for (i, &volume) in self.mix.iter().enumerate() {
            let offset = MIX_OFFSET + i * 4;
            bytes[offset..offset + 4].copy_from_slice(&volume.to_le_bytes());
        }
        bytes[100] = u8::from(self.is_used);
        // bytes 101..112 stay padding (0).
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{MIX_COUNT, VoiceChannelResourceInParameter};

    #[test]
    fn size_is_one_hundred_twelve_bytes() {
        assert_eq!(VoiceChannelResourceInParameter::SIZE, 112);
        assert_eq!(MIX_COUNT, 24);
    }

    #[test]
    fn round_trips_through_bytes() {
        let mut mix = [0.0f32; MIX_COUNT];
        mix[0] = 1.0;
        mix[1] = -0.5;
        mix[23] = 0.25;
        let param = VoiceChannelResourceInParameter {
            id: 9,
            mix,
            is_used: true,
        };
        assert_eq!(
            VoiceChannelResourceInParameter::from_bytes(&param.to_bytes()),
            Some(param)
        );
    }

    #[test]
    fn parses_known_field_offsets() {
        let mut bytes = [0u8; 112];
        bytes[0..4].copy_from_slice(&9u32.to_le_bytes()); // id
        bytes[4..8].copy_from_slice(&1.0f32.to_le_bytes()); // mix[0]
        bytes[100] = 1; // is_used
        let param = VoiceChannelResourceInParameter::from_bytes(&bytes).unwrap();
        assert_eq!(param.id, 9);
        assert!((param.mix[0] - 1.0).abs() < 1e-6);
        assert!(param.is_used);
    }

    #[test]
    fn rejects_short_buffers() {
        assert_eq!(
            VoiceChannelResourceInParameter::from_bytes(&[0u8; 111]),
            None
        );
    }
}
