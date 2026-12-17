// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Mix update parameters. Port of C# `MixParameter`.
//!
//! A mix sums its source buffers (each scaled by a per-source-per-destination
//! volume in the `mix_buffer_volume` matrix) and routes the result to another
//! mix or a splitter. Each `RequestUpdate` carries one of these per mix.

use super::{read_f32, read_i32, read_u32};

/// The maximum mix buffer count (C# `Constants.MixBufferCountMax`).
const MIX_BUFFER_COUNT_MAX: usize = 24;
/// The number of entries in the mix-buffer volume matrix
/// (`MixBufferCountMax * MixBufferCountMax`).
const MIX_VOLUME_COUNT: usize = MIX_BUFFER_COUNT_MAX * MIX_BUFFER_COUNT_MAX;
/// Byte offset of the mix-buffer volume matrix within the packed parameter.
const MIX_VOLUME_OFFSET: usize = 36;

/// Per-mix input for a `RequestUpdate`. Mirrors C# `MixParameter`.
#[derive(Debug, Clone, PartialEq)]
pub struct MixParameter {
    /// Base volume of the mix.
    pub volume: f32,
    /// Target sample rate of the mix.
    pub sample_rate: u32,
    /// Target buffer count.
    pub buffer_count: u32,
    /// Whether the mix is in use.
    pub is_used: bool,
    /// Whether the mix was changed this update.
    pub is_dirty: bool,
    /// The id of the mix.
    pub mix_id: i32,
    /// The effect count (client side).
    pub effect_count: u32,
    /// The mix node id.
    pub node_id: i32,
    /// The mix-buffer volume matrix (`source * destination`), used when no
    /// splitter is specified.
    pub mix_buffer_volume: [f32; MIX_VOLUME_COUNT],
    /// The mix that receives this mix's output.
    pub destination_mix_id: i32,
    /// The splitter that receives this mix's output.
    pub destination_splitter_id: u32,
}

impl Default for MixParameter {
    fn default() -> Self {
        Self {
            volume: 0.0,
            sample_rate: 0,
            buffer_count: 0,
            is_used: false,
            is_dirty: false,
            mix_id: 0,
            effect_count: 0,
            node_id: 0,
            mix_buffer_volume: [0.0; MIX_VOLUME_COUNT],
            destination_mix_id: 0,
            destination_splitter_id: 0,
        }
    }
}

impl MixParameter {
    /// The packed wire size of the parameter, in bytes.
    pub const SIZE: usize = 2352;

    /// Parses the parameter from its packed little-endian wire bytes, or `None`
    /// if the buffer is too short.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        let mut mix_buffer_volume = [0.0f32; MIX_VOLUME_COUNT];
        for (i, slot) in mix_buffer_volume.iter_mut().enumerate() {
            *slot = read_f32(bytes, MIX_VOLUME_OFFSET + i * 4)?;
        }
        Some(Self {
            volume: read_f32(bytes, 0)?,
            sample_rate: read_u32(bytes, 4)?,
            buffer_count: read_u32(bytes, 8)?,
            is_used: bytes[12] != 0,
            is_dirty: bytes[13] != 0,
            // bytes 14..16 are reserved.
            mix_id: read_i32(bytes, 16)?,
            effect_count: read_u32(bytes, 20)?,
            node_id: read_i32(bytes, 24)?,
            // bytes 28..36 are reserved.
            mix_buffer_volume,
            destination_mix_id: read_i32(bytes, 2340)?,
            destination_splitter_id: read_u32(bytes, 2344)?,
            // bytes 2348..2352 are reserved.
        })
    }

    /// Serialises the parameter back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..4].copy_from_slice(&self.volume.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.sample_rate.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.buffer_count.to_le_bytes());
        bytes[12] = u8::from(self.is_used);
        bytes[13] = u8::from(self.is_dirty);
        // bytes 14..16 reserved.
        bytes[16..20].copy_from_slice(&self.mix_id.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.effect_count.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.node_id.to_le_bytes());
        // bytes 28..36 reserved.
        for (i, &volume) in self.mix_buffer_volume.iter().enumerate() {
            let offset = MIX_VOLUME_OFFSET + i * 4;
            bytes[offset..offset + 4].copy_from_slice(&volume.to_le_bytes());
        }
        bytes[2340..2344].copy_from_slice(&self.destination_mix_id.to_le_bytes());
        bytes[2344..2348].copy_from_slice(&self.destination_splitter_id.to_le_bytes());
        // bytes 2348..2352 reserved.
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{MIX_VOLUME_COUNT, MixParameter};

    #[test]
    fn size_is_correct() {
        assert_eq!(MixParameter::SIZE, 2352);
        assert_eq!(MIX_VOLUME_COUNT, 576);
    }

    #[test]
    fn round_trips_through_bytes() {
        let mut mix_buffer_volume = [0.0f32; MIX_VOLUME_COUNT];
        mix_buffer_volume[0] = 1.0;
        mix_buffer_volume[25] = -0.5; // source 1 -> destination 1
        mix_buffer_volume[575] = 0.25; // last entry
        let param = MixParameter {
            volume: 0.75,
            sample_rate: 48000,
            buffer_count: 2,
            is_used: true,
            is_dirty: true,
            mix_id: 3,
            effect_count: 1,
            node_id: 42,
            mix_buffer_volume,
            destination_mix_id: -1,
            destination_splitter_id: 7,
        };
        assert_eq!(MixParameter::from_bytes(&param.to_bytes()), Some(param));
    }

    #[test]
    fn parses_known_field_offsets() {
        let mut bytes = [0u8; 2352];
        bytes[0..4].copy_from_slice(&0.75f32.to_le_bytes()); // volume
        bytes[12] = 1; // is_used
        bytes[16..20].copy_from_slice(&3i32.to_le_bytes()); // mix_id
        bytes[36..40].copy_from_slice(&1.0f32.to_le_bytes()); // mix_buffer_volume[0]
        bytes[2340..2344].copy_from_slice(&(-1i32).to_le_bytes()); // destination_mix_id
        bytes[2344..2348].copy_from_slice(&7u32.to_le_bytes()); // destination_splitter_id

        let param = MixParameter::from_bytes(&bytes).unwrap();
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} != {b}");
        approx(param.volume, 0.75);
        assert!(param.is_used);
        assert_eq!(param.mix_id, 3);
        approx(param.mix_buffer_volume[0], 1.0);
        assert_eq!(param.destination_mix_id, -1);
        assert_eq!(param.destination_splitter_id, 7);
    }

    #[test]
    fn rejects_short_buffers() {
        assert_eq!(MixParameter::from_bytes(&[0u8; 2351]), None);
    }
}
