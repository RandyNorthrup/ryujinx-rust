// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Voice update parameters. Port of C# `VoiceInParameter1`, its embedded
//! `WaveBufferInternal`, `VoiceOutStatus`, and the voice enums.
//!
//! The voice is the renderer's source node: it decodes a queue of wave buffers
//! (PCM/ADPCM), pitch-shifts/resamples, applies up to two biquad filters, and
//! routes the result to a mix or splitter. Each `RequestUpdate` carries one
//! [`VoiceInParameter`] per voice and the server replies with a
//! [`VoiceOutStatus`].

use super::{
    BiquadFilterParameter1, BiquadFilterParameter2, read_f32, read_i32, read_u16, read_u32,
    read_u64,
};

/// The play state a voice is asked to be in. Mirrors C# `Common/PlayState`
/// (a `byte` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlayState {
    /// Start (play).
    #[default]
    Start,
    /// Stop.
    Stop,
    /// Pause.
    Pause,
}

impl PlayState {
    /// Parses the wire byte, or `None` if it is not a known state.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Start),
            1 => Some(Self::Stop),
            2 => Some(Self::Pause),
            _ => None,
        }
    }

    /// The wire byte for this state.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Start => 0,
            Self::Stop => 1,
            Self::Pause => 2,
        }
    }
}

/// A voice's sample format. Mirrors C# `Audio.Common.SampleFormat` (a `byte`
/// enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SampleFormat {
    /// Invalid.
    #[default]
    Invalid,
    /// PCM8 (unsupported).
    PcmInt8,
    /// PCM16.
    PcmInt16,
    /// PCM24 (unsupported).
    PcmInt24,
    /// PCM32.
    PcmInt32,
    /// PCM float.
    PcmFloat,
    /// GC-ADPCM.
    Adpcm,
}

impl SampleFormat {
    /// Parses the wire byte, or `None` if it is not a known format.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Invalid),
            1 => Some(Self::PcmInt8),
            2 => Some(Self::PcmInt16),
            3 => Some(Self::PcmInt24),
            4 => Some(Self::PcmInt32),
            5 => Some(Self::PcmFloat),
            6 => Some(Self::Adpcm),
            _ => None,
        }
    }

    /// The wire byte for this format.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Invalid => 0,
            Self::PcmInt8 => 1,
            Self::PcmInt16 => 2,
            Self::PcmInt24 => 3,
            Self::PcmInt32 => 4,
            Self::PcmFloat => 5,
            Self::Adpcm => 6,
        }
    }
}

/// A voice's sample-rate-conversion quality. Mirrors C#
/// `SampleRateConversionQuality` (a `byte` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SampleRateConversionQuality {
    /// 4-sample interpolation.
    #[default]
    Default,
    /// 8-sample interpolation.
    High,
    /// 1-sample (low) interpolation.
    Low,
}

impl SampleRateConversionQuality {
    /// Parses the wire byte, or `None` if it is not a known quality.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Default),
            1 => Some(Self::High),
            2 => Some(Self::Low),
            _ => None,
        }
    }

    /// The wire byte for this quality.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Default => 0,
            Self::High => 1,
            Self::Low => 2,
        }
    }
}

/// `DecodingBehaviour` flag: reset the played-sample accumulator when looping.
pub const DECODING_BEHAVIOUR_RESET_PLAYED_SAMPLE_COUNT_WHEN_LOOPING: u16 = 1;
/// `DecodingBehaviour` flag: skip pitch and sample-rate conversion.
pub const DECODING_BEHAVIOUR_SKIP_PITCH_AND_SAMPLE_RATE_CONVERSION: u16 = 2;

/// A voice wave buffer: a queued block of sample data. Mirrors C#
/// `VoiceInParameter1.WaveBufferInternal` (56 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WaveBufferInternal {
    /// Guest address of the sample data.
    pub address: u64,
    /// Size of the sample data, in bytes.
    pub size: u64,
    /// Offset of the first sample to play.
    pub start_sample_offset: u32,
    /// Offset of the last sample to play.
    pub end_sample_offset: u32,
    /// Whether to loop at `end_sample_offset`.
    pub should_loop: bool,
    /// Whether this is the last wave buffer of the voice.
    pub is_end_of_stream: bool,
    /// Whether the server should update its internal state for this buffer.
    pub sent_to_server: bool,
    /// Number of times to loop (`0` = forever; REV8).
    pub loop_count: i32,
    /// Guest address of the decoder context (GC-ADPCM coefficients).
    pub context_address: u64,
    /// Size of the decoder context.
    pub context_size: u64,
    /// First sample offset when looping (REV8).
    pub loop_first_sample_offset: u32,
    /// Last sample offset when looping (REV8).
    pub loop_last_sample_offset: u32,
}

impl WaveBufferInternal {
    /// The packed wire size of one wave buffer, in bytes.
    pub const SIZE: usize = 0x38;

    /// Parses one wave buffer from its packed wire bytes, or `None` if too short.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            address: read_u64(bytes, 0)?,
            size: read_u64(bytes, 8)?,
            start_sample_offset: read_u32(bytes, 16)?,
            end_sample_offset: read_u32(bytes, 20)?,
            should_loop: bytes[24] != 0,
            is_end_of_stream: bytes[25] != 0,
            sent_to_server: bytes[26] != 0,
            // byte 27 is reserved.
            loop_count: read_i32(bytes, 28)?,
            context_address: read_u64(bytes, 32)?,
            context_size: read_u64(bytes, 40)?,
            loop_first_sample_offset: read_u32(bytes, 48)?,
            loop_last_sample_offset: read_u32(bytes, 52)?,
        })
    }

    /// Serialises one wave buffer to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..8].copy_from_slice(&self.address.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.size.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.start_sample_offset.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.end_sample_offset.to_le_bytes());
        bytes[24] = u8::from(self.should_loop);
        bytes[25] = u8::from(self.is_end_of_stream);
        bytes[26] = u8::from(self.sent_to_server);
        bytes[28..32].copy_from_slice(&self.loop_count.to_le_bytes());
        bytes[32..40].copy_from_slice(&self.context_address.to_le_bytes());
        bytes[40..48].copy_from_slice(&self.context_size.to_le_bytes());
        bytes[48..52].copy_from_slice(&self.loop_first_sample_offset.to_le_bytes());
        bytes[52..56].copy_from_slice(&self.loop_last_sample_offset.to_le_bytes());
        bytes
    }
}

/// Per-voice input for a `RequestUpdate`. Mirrors C# `VoiceInParameter1`
/// (368 bytes).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct VoiceInParameter {
    /// Voice id.
    pub id: i32,
    /// Voice node id.
    pub node_id: i32,
    /// Whether the voice is new.
    pub is_new: bool,
    /// Whether the voice is in use.
    pub in_use: bool,
    /// The requested play state.
    pub play_state: PlayState,
    /// The sample format.
    pub sample_format: SampleFormat,
    /// The voice's source sample rate.
    pub sample_rate: u32,
    /// The voice's priority.
    pub priority: u32,
    /// Sorting order within a priority.
    pub sorting_order: u32,
    /// The channel count.
    pub channel_count: u32,
    /// The playback pitch.
    pub pitch: f32,
    /// The output volume.
    pub volume: f32,
    /// Up to two fixed-point biquad filters (`VoiceInParameter1`, REV1-14).
    pub biquad_filters: [BiquadFilterParameter1; 2],
    /// Up to two floating-point biquad filters (`VoiceInParameter2`, REV15+;
    /// populated via `to_float()` when parsed from v1).
    pub biquad_filters_float: [BiquadFilterParameter2; 2],
    /// Total wave-buffer count.
    pub wave_buffers_count: u32,
    /// Index of the currently playing wave buffer.
    pub wave_buffers_index: u32,
    /// Decoder-state guest address (GC-ADPCM coefficients).
    pub data_source_state_address: u64,
    /// Decoder-state size.
    pub data_source_state_size: u64,
    /// Target mix id.
    pub mix_id: i32,
    /// Target splitter id.
    pub splitter_id: u32,
    /// The voice's wave buffers.
    pub wave_buffers: [WaveBufferInternal; 4],
    /// Channel resource ids for the voice's channels.
    pub channel_resource_ids: [i32; 6],
    /// Whether to reset the voice-drop flag this update.
    pub reset_voice_drop_flag: bool,
    /// Number of wave buffers to flush (skip and mark played; REV5).
    pub flush_wave_buffer_count: u8,
    /// Decoding-behaviour flags (REV5; see the `DECODING_BEHAVIOUR_*` constants).
    pub decoding_behaviour: u16,
    /// Sample-rate-conversion quality (REV8).
    pub src_quality: SampleRateConversionQuality,
    /// Removed-codec leftover (external context address).
    pub external_context: u32,
    /// Removed-codec leftover (external context size).
    pub external_context_size: u32,
}

impl VoiceInParameter {
    /// The packed wire size of `VoiceInParameter1` (REV1-14), in bytes.
    pub const SIZE: usize = 0x170;
    /// The packed wire size of `VoiceInParameter2` (REV15+), in bytes.
    pub const SIZE_V2: usize = 0x188;

    /// Returns the effective float biquad filters: prefers `biquad_filters_float`
    /// when enabled, otherwise converts fixed-point `biquad_filters` to float.
    #[must_use]
    pub fn effective_biquad_filters(&self) -> [BiquadFilterParameter2; 2] {
        [
            if self.biquad_filters_float[0].enable {
                self.biquad_filters_float[0]
            } else {
                self.biquad_filters[0].to_float()
            },
            if self.biquad_filters_float[1].enable {
                self.biquad_filters_float[1]
            } else {
                self.biquad_filters[1].to_float()
            },
        ]
    }

    /// Parses `VoiceInParameter1` (REV1-14, `0x170` bytes) from its packed wire
    /// bytes, or `None` if too short or an active voice has an unknown enum.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        let in_use = bytes[9] != 0;
        let play_state = if in_use {
            PlayState::from_u8(bytes[10])?
        } else {
            PlayState::from_u8(bytes[10]).unwrap_or_default()
        };
        let sample_format = if in_use {
            SampleFormat::from_u8(bytes[11])?
        } else {
            SampleFormat::from_u8(bytes[11]).unwrap_or_default()
        };
        let src_quality = if in_use {
            SampleRateConversionQuality::from_u8(bytes[350])?
        } else {
            SampleRateConversionQuality::from_u8(bytes[350]).unwrap_or_default()
        };
        let biquad_filters = [
            BiquadFilterParameter1::from_bytes(bytes.get(36..)?)?,
            BiquadFilterParameter1::from_bytes(bytes.get(48..)?)?,
        ];
        let biquad_filters_float = [biquad_filters[0].to_float(), biquad_filters[1].to_float()];
        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        for (i, wave_buffer) in wave_buffers.iter_mut().enumerate() {
            let offset = 96 + i * WaveBufferInternal::SIZE;
            *wave_buffer = WaveBufferInternal::from_bytes(bytes.get(offset..)?)?;
        }
        let mut channel_resource_ids = [0i32; 6];
        for (i, id) in channel_resource_ids.iter_mut().enumerate() {
            *id = read_i32(bytes, 320 + i * 4)?;
        }
        Some(Self {
            id: read_i32(bytes, 0)?,
            node_id: read_i32(bytes, 4)?,
            is_new: bytes[8] != 0,
            in_use,
            play_state,
            sample_format,
            sample_rate: read_u32(bytes, 12)?,
            priority: read_u32(bytes, 16)?,
            sorting_order: read_u32(bytes, 20)?,
            channel_count: read_u32(bytes, 24)?,
            pitch: read_f32(bytes, 28)?,
            volume: read_f32(bytes, 32)?,
            biquad_filters,
            biquad_filters_float,
            wave_buffers_count: read_u32(bytes, 60)?,
            wave_buffers_index: read_u32(bytes, 64)?,
            // bytes 68..72 reserved.
            data_source_state_address: read_u64(bytes, 72)?,
            data_source_state_size: read_u64(bytes, 80)?,
            mix_id: read_i32(bytes, 88)?,
            splitter_id: read_u32(bytes, 92)?,
            wave_buffers,
            channel_resource_ids,
            reset_voice_drop_flag: bytes[344] != 0,
            flush_wave_buffer_count: bytes[345],
            // bytes 346..348 reserved.
            decoding_behaviour: read_u16(bytes, 348)?,
            src_quality,
            external_context: read_u32(bytes, 351)?,
            external_context_size: read_u32(bytes, 355)?,
            // bytes 359..368 reserved.
        })
    }

    /// Parses `VoiceInParameter2` (REV15+, `0x188` bytes, floating-point biquad
    /// filters) from its packed wire bytes, or `None` if too short or invalid.
    #[must_use]
    pub fn from_bytes_v2(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE_V2 {
            return None;
        }
        let in_use = bytes[9] != 0;
        let play_state = if in_use {
            PlayState::from_u8(bytes[10])?
        } else {
            PlayState::from_u8(bytes[10]).unwrap_or_default()
        };
        let sample_format = if in_use {
            SampleFormat::from_u8(bytes[11])?
        } else {
            SampleFormat::from_u8(bytes[11]).unwrap_or_default()
        };
        let src_quality = if in_use {
            SampleRateConversionQuality::from_u8(bytes[374])?
        } else {
            SampleRateConversionQuality::from_u8(bytes[374]).unwrap_or_default()
        };
        let biquad_filters_float = [
            BiquadFilterParameter2::from_bytes(bytes.get(36..)?)?,
            BiquadFilterParameter2::from_bytes(bytes.get(60..)?)?,
        ];
        let mut wave_buffers = [WaveBufferInternal::default(); 4];
        for (i, wave_buffer) in wave_buffers.iter_mut().enumerate() {
            let offset = 120 + i * WaveBufferInternal::SIZE;
            *wave_buffer = WaveBufferInternal::from_bytes(bytes.get(offset..)?)?;
        }
        let mut channel_resource_ids = [0i32; 6];
        for (i, id) in channel_resource_ids.iter_mut().enumerate() {
            *id = read_i32(bytes, 344 + i * 4)?;
        }
        Some(Self {
            id: read_i32(bytes, 0)?,
            node_id: read_i32(bytes, 4)?,
            is_new: bytes[8] != 0,
            in_use,
            play_state,
            sample_format,
            sample_rate: read_u32(bytes, 12)?,
            priority: read_u32(bytes, 16)?,
            sorting_order: read_u32(bytes, 20)?,
            channel_count: read_u32(bytes, 24)?,
            pitch: read_f32(bytes, 28)?,
            volume: read_f32(bytes, 32)?,
            biquad_filters: [BiquadFilterParameter1::default(); 2],
            biquad_filters_float,
            wave_buffers_count: read_u32(bytes, 84)?,
            wave_buffers_index: read_u32(bytes, 88)?,
            // bytes 92..96 reserved.
            data_source_state_address: read_u64(bytes, 96)?,
            data_source_state_size: read_u64(bytes, 104)?,
            mix_id: read_i32(bytes, 112)?,
            splitter_id: read_u32(bytes, 116)?,
            wave_buffers,
            channel_resource_ids,
            reset_voice_drop_flag: bytes[368] != 0,
            flush_wave_buffer_count: bytes[369],
            // bytes 370..372 reserved.
            decoding_behaviour: read_u16(bytes, 372)?,
            src_quality,
            external_context: read_u32(bytes, 375)?,
            external_context_size: read_u32(bytes, 379)?,
            // bytes 383..392 reserved.
        })
    }

    /// Serialises the parameter to `VoiceInParameter1` packed wire bytes.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..4].copy_from_slice(&self.id.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.node_id.to_le_bytes());
        bytes[8] = u8::from(self.is_new);
        bytes[9] = u8::from(self.in_use);
        bytes[10] = self.play_state.to_u8();
        bytes[11] = self.sample_format.to_u8();
        bytes[12..16].copy_from_slice(&self.sample_rate.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.priority.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.sorting_order.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.channel_count.to_le_bytes());
        bytes[28..32].copy_from_slice(&self.pitch.to_le_bytes());
        bytes[32..36].copy_from_slice(&self.volume.to_le_bytes());
        bytes[36..48].copy_from_slice(&self.biquad_filters[0].to_bytes());
        bytes[48..60].copy_from_slice(&self.biquad_filters[1].to_bytes());
        bytes[60..64].copy_from_slice(&self.wave_buffers_count.to_le_bytes());
        bytes[64..68].copy_from_slice(&self.wave_buffers_index.to_le_bytes());
        bytes[72..80].copy_from_slice(&self.data_source_state_address.to_le_bytes());
        bytes[80..88].copy_from_slice(&self.data_source_state_size.to_le_bytes());
        bytes[88..92].copy_from_slice(&self.mix_id.to_le_bytes());
        bytes[92..96].copy_from_slice(&self.splitter_id.to_le_bytes());
        for (i, wave_buffer) in self.wave_buffers.iter().enumerate() {
            let offset = 96 + i * WaveBufferInternal::SIZE;
            bytes[offset..offset + WaveBufferInternal::SIZE]
                .copy_from_slice(&wave_buffer.to_bytes());
        }
        for (i, id) in self.channel_resource_ids.iter().enumerate() {
            let offset = 320 + i * 4;
            bytes[offset..offset + 4].copy_from_slice(&id.to_le_bytes());
        }
        bytes[344] = u8::from(self.reset_voice_drop_flag);
        bytes[345] = self.flush_wave_buffer_count;
        bytes[348..350].copy_from_slice(&self.decoding_behaviour.to_le_bytes());
        bytes[350] = self.src_quality.to_u8();
        bytes[351..355].copy_from_slice(&self.external_context.to_le_bytes());
        bytes[355..359].copy_from_slice(&self.external_context_size.to_le_bytes());
        bytes
    }

    /// Serialises the parameter to `VoiceInParameter2` (REV15+) packed wire bytes.
    #[must_use]
    pub fn to_bytes_v2(&self) -> [u8; Self::SIZE_V2] {
        let mut bytes = [0u8; Self::SIZE_V2];
        bytes[0..4].copy_from_slice(&self.id.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.node_id.to_le_bytes());
        bytes[8] = u8::from(self.is_new);
        bytes[9] = u8::from(self.in_use);
        bytes[10] = self.play_state.to_u8();
        bytes[11] = self.sample_format.to_u8();
        bytes[12..16].copy_from_slice(&self.sample_rate.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.priority.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.sorting_order.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.channel_count.to_le_bytes());
        bytes[28..32].copy_from_slice(&self.pitch.to_le_bytes());
        bytes[32..36].copy_from_slice(&self.volume.to_le_bytes());
        let filters = self.effective_biquad_filters();
        bytes[36..60].copy_from_slice(&filters[0].to_bytes());
        bytes[60..84].copy_from_slice(&filters[1].to_bytes());
        bytes[84..88].copy_from_slice(&self.wave_buffers_count.to_le_bytes());
        bytes[88..92].copy_from_slice(&self.wave_buffers_index.to_le_bytes());
        bytes[96..104].copy_from_slice(&self.data_source_state_address.to_le_bytes());
        bytes[104..112].copy_from_slice(&self.data_source_state_size.to_le_bytes());
        bytes[112..116].copy_from_slice(&self.mix_id.to_le_bytes());
        bytes[116..120].copy_from_slice(&self.splitter_id.to_le_bytes());
        for (i, wave_buffer) in self.wave_buffers.iter().enumerate() {
            let offset = 120 + i * WaveBufferInternal::SIZE;
            bytes[offset..offset + WaveBufferInternal::SIZE]
                .copy_from_slice(&wave_buffer.to_bytes());
        }
        for (i, id) in self.channel_resource_ids.iter().enumerate() {
            let offset = 344 + i * 4;
            bytes[offset..offset + 4].copy_from_slice(&id.to_le_bytes());
        }
        bytes[368] = u8::from(self.reset_voice_drop_flag);
        bytes[369] = self.flush_wave_buffer_count;
        bytes[372..374].copy_from_slice(&self.decoding_behaviour.to_le_bytes());
        bytes[374] = self.src_quality.to_u8();
        bytes[375..379].copy_from_slice(&self.external_context.to_le_bytes());
        bytes[379..383].copy_from_slice(&self.external_context_size.to_le_bytes());
        bytes
    }
}

/// Per-voice output for a `RequestUpdate`: playback progress reported back to
/// the guest. Mirrors C# `VoiceOutStatus` (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VoiceOutStatus {
    /// Total samples played (reset on end-of-stream / certain loops).
    pub played_sample_count: u64,
    /// Total wave buffers consumed.
    pub played_wave_buffers_count: u32,
    /// Whether the voice was dropped this update.
    pub voice_drop_flag: bool,
}

impl VoiceOutStatus {
    /// The packed wire size of the status, in bytes (incl. 3 reserved).
    pub const SIZE: usize = 16;

    /// Parses the status from its packed wire bytes, or `None` if too short.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            played_sample_count: read_u64(bytes, 0)?,
            played_wave_buffers_count: read_u32(bytes, 8)?,
            voice_drop_flag: bytes[12] != 0,
            // bytes 13..16 are reserved.
        })
    }

    /// Serialises the status back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..8].copy_from_slice(&self.played_sample_count.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.played_wave_buffers_count.to_le_bytes());
        bytes[12] = u8::from(self.voice_drop_flag);
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PlayState, SampleFormat, SampleRateConversionQuality, VoiceInParameter, VoiceOutStatus,
        WaveBufferInternal,
    };
    use crate::renderer::parameter::{BiquadFilterParameter1, BiquadFilterParameter2};

    #[test]
    fn voice_enums_round_trip() {
        for v in 0..=2u8 {
            assert_eq!(PlayState::from_u8(v).unwrap().to_u8(), v);
            assert_eq!(SampleRateConversionQuality::from_u8(v).unwrap().to_u8(), v);
        }
        assert_eq!(PlayState::from_u8(3), None);
        for v in 0..=6u8 {
            assert_eq!(SampleFormat::from_u8(v).unwrap().to_u8(), v);
        }
        assert_eq!(SampleFormat::from_u8(7), None);
    }

    #[test]
    fn wave_buffer_size_round_trip_and_offsets() {
        assert_eq!(WaveBufferInternal::SIZE, 56);
        let wave_buffer = WaveBufferInternal {
            address: 0x1000,
            size: 0x800,
            start_sample_offset: 10,
            end_sample_offset: 480,
            should_loop: true,
            is_end_of_stream: true,
            sent_to_server: false,
            loop_count: 3,
            context_address: 0x2000,
            context_size: 0x40,
            loop_first_sample_offset: 5,
            loop_last_sample_offset: 470,
        };
        assert_eq!(
            WaveBufferInternal::from_bytes(&wave_buffer.to_bytes()),
            Some(wave_buffer)
        );
    }

    #[test]
    fn voice_in_parameter_size_and_round_trip() {
        assert_eq!(VoiceInParameter::SIZE, 368);
        let mut param = VoiceInParameter {
            id: 1,
            node_id: 2,
            is_new: true,
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::Adpcm,
            sample_rate: 48000,
            priority: 16,
            sorting_order: 1,
            channel_count: 2,
            pitch: 1.0,
            volume: 0.8,
            biquad_filters: [BiquadFilterParameter1::default(); 2],
            biquad_filters_float: [BiquadFilterParameter2::default(); 2],
            wave_buffers_count: 1,
            wave_buffers_index: 0,
            data_source_state_address: 0x3000,
            data_source_state_size: 0x100,
            mix_id: 0,
            splitter_id: u32::MAX,
            wave_buffers: [WaveBufferInternal::default(); 4],
            channel_resource_ids: [10, 11, 12, 13, 14, 15],
            reset_voice_drop_flag: false,
            flush_wave_buffer_count: 0,
            decoding_behaviour: 1,
            src_quality: SampleRateConversionQuality::High,
            external_context: 0,
            external_context_size: 0,
        };
        param.biquad_filters[0].enable = true;
        param.biquad_filters[0].numerator = [100, 200, 300];
        param.biquad_filters_float[0] = param.biquad_filters[0].to_float();
        param.wave_buffers[0].address = 0x5000;
        param.wave_buffers[0].should_loop = true;
        assert_eq!(VoiceInParameter::from_bytes(&param.to_bytes()), Some(param));
    }

    #[test]
    fn voice_in_parameter_v2_size_and_round_trip() {
        assert_eq!(VoiceInParameter::SIZE_V2, 0x188);
        let mut param = VoiceInParameter {
            id: 3,
            node_id: 4,
            is_new: true,
            in_use: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmFloat,
            sample_rate: 48000,
            priority: 8,
            sorting_order: 2,
            channel_count: 2,
            pitch: 1.5,
            volume: 0.75,
            wave_buffers_count: 2,
            data_source_state_address: 0x4000,
            data_source_state_size: 0x80,
            mix_id: 1,
            splitter_id: 7,
            channel_resource_ids: [20, 21, 22, 23, 24, 25],
            src_quality: SampleRateConversionQuality::Low,
            ..VoiceInParameter::default()
        };
        param.biquad_filters_float[0] = BiquadFilterParameter2 {
            enable: true,
            numerator: [0.5, 0.25, -0.125],
            denominator: [0.1, -0.2],
        };
        param.wave_buffers[0].address = 0x8000;
        let bytes = param.to_bytes_v2();
        let parsed = VoiceInParameter::from_bytes_v2(&bytes).unwrap();
        assert_eq!(parsed, param);
        assert_eq!(VoiceInParameter::from_bytes_v2(&[0u8; 0x187]), None);
    }

    #[test]
    fn voice_in_parameter_known_offsets() {
        let mut bytes = [0u8; 368];
        bytes[0..4].copy_from_slice(&7i32.to_le_bytes()); // id
        bytes[11] = 6; // sample_format = Adpcm
        bytes[12..16].copy_from_slice(&48000u32.to_le_bytes()); // sample_rate
        bytes[88..92].copy_from_slice(&3i32.to_le_bytes()); // mix_id
        bytes[320..324].copy_from_slice(&99i32.to_le_bytes()); // channel_resource_ids[0]
        let param = VoiceInParameter::from_bytes(&bytes).unwrap();
        assert_eq!(param.id, 7);
        assert_eq!(param.sample_format, SampleFormat::Adpcm);
        assert_eq!(param.sample_rate, 48000);
        assert_eq!(param.mix_id, 3);
        assert_eq!(param.channel_resource_ids[0], 99);
    }

    #[test]
    fn voice_out_status_round_trip() {
        assert_eq!(VoiceOutStatus::SIZE, 16);
        let status = VoiceOutStatus {
            played_sample_count: 48_000,
            played_wave_buffers_count: 3,
            voice_drop_flag: true,
        };
        assert_eq!(VoiceOutStatus::from_bytes(&status.to_bytes()), Some(status));
    }

    #[test]
    fn rejects_short_buffers() {
        assert_eq!(VoiceInParameter::from_bytes(&[0u8; 367]), None);
        assert_eq!(WaveBufferInternal::from_bytes(&[0u8; 55]), None);
        assert_eq!(VoiceOutStatus::from_bytes(&[0u8; 15]), None);
    }
}
