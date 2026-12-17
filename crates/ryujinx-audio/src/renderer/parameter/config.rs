// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The audio-renderer user configuration. Port of C#
//! `Renderer/Parameter/AudioRendererConfiguration` (and the
//! `Server/Types` rendering-device/execution-mode enums).
//!
//! This 52-byte, packed, little-endian struct is what a guest passes to
//! `OpenAudioRenderer`/`GetAudioRendererWorkBufferSize`: it sizes the renderer
//! (voice/mix/effect/sink/splitter counts, sample rate/count) and carries the
//! revision the [`BehaviourInfo`](super::super::server::BehaviourInfo) gates on.

/// The renderer's target rendering device. Mirrors C#
/// `Server/Types/AudioRendererRenderingDevice` (a `byte` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderingDevice {
    /// Rendering on the DSP (the only supported device).
    #[default]
    Dsp,
    /// Rendering on the CPU.
    Cpu,
}

impl RenderingDevice {
    /// Parses the wire byte, or `None` if it is not a known device.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Dsp),
            1 => Some(Self::Cpu),
            _ => None,
        }
    }

    /// The wire byte for this device.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Dsp => 0,
            Self::Cpu => 1,
        }
    }
}

/// The renderer's execution mode. Mirrors C#
/// `Server/Types/AudioRendererExecutionMode` (a `byte` enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionMode {
    /// Commands are sent to the DSP automatically at a fixed rate.
    #[default]
    Auto,
    /// The renderer is driven manually (not supported on the DSP).
    Manual,
}

impl ExecutionMode {
    /// Parses the wire byte, or `None` if it is not a known mode.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Auto),
            1 => Some(Self::Manual),
            _ => None,
        }
    }

    /// The wire byte for this mode.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Manual => 1,
        }
    }
}

use super::{read_i32, read_u32};

/// The audio-renderer user configuration. Mirrors C#
/// `AudioRendererConfiguration`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioRendererConfiguration {
    /// Target sample rate (only 32000 and 48000 are valid).
    pub sample_rate: u32,
    /// Target sample count per DSP update.
    pub sample_count: u32,
    /// Maximum mix buffer count.
    pub mix_buffer_count: u32,
    /// Maximum sub-mix count.
    pub sub_mix_buffer_count: u32,
    /// Maximum voice count.
    pub voice_count: u32,
    /// Maximum sink count.
    pub sink_count: u32,
    /// Maximum effect count.
    pub effect_count: u32,
    /// Maximum performance-metric frame count.
    pub performance_metric_frames_count: u32,
    /// Whether the renderer may drop voices to stay within budget.
    pub voice_drop_enabled: bool,
    /// Target rendering device (must be [`RenderingDevice::Dsp`]).
    pub rendering_device: RenderingDevice,
    /// Target execution mode (must be [`ExecutionMode::Auto`]).
    pub execution_mode: ExecutionMode,
    /// Maximum splitter count.
    pub splitter_count: u32,
    /// Maximum splitter-destination count.
    pub splitter_destination_count: u32,
    /// External context size (a removed-codec leftover; `0` from REV8).
    pub external_context_size: u32,
    /// The user audio revision magic (see [`BehaviourInfo`]).
    ///
    /// [`BehaviourInfo`]: super::super::server::BehaviourInfo
    pub revision: i32,
}

impl AudioRendererConfiguration {
    /// The packed wire size of the configuration, in bytes.
    pub const SIZE: usize = 52;

    /// Parses the configuration from its packed little-endian wire bytes, or
    /// `None` if the buffer is too short or a device/mode byte is unknown.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            sample_rate: read_u32(bytes, 0)?,
            sample_count: read_u32(bytes, 4)?,
            mix_buffer_count: read_u32(bytes, 8)?,
            sub_mix_buffer_count: read_u32(bytes, 12)?,
            voice_count: read_u32(bytes, 16)?,
            sink_count: read_u32(bytes, 20)?,
            effect_count: read_u32(bytes, 24)?,
            performance_metric_frames_count: read_u32(bytes, 28)?,
            voice_drop_enabled: bytes[32] != 0,
            // byte 33 is reserved.
            rendering_device: RenderingDevice::from_u8(bytes[34])?,
            execution_mode: ExecutionMode::from_u8(bytes[35])?,
            splitter_count: read_u32(bytes, 36)?,
            splitter_destination_count: read_u32(bytes, 40)?,
            external_context_size: read_u32(bytes, 44)?,
            revision: read_i32(bytes, 48)?,
        })
    }

    /// Serialises the configuration back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..4].copy_from_slice(&self.sample_rate.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.sample_count.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.mix_buffer_count.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.sub_mix_buffer_count.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.voice_count.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.sink_count.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.effect_count.to_le_bytes());
        bytes[28..32].copy_from_slice(&self.performance_metric_frames_count.to_le_bytes());
        bytes[32] = u8::from(self.voice_drop_enabled);
        // byte 33 stays reserved (0).
        bytes[34] = self.rendering_device.to_u8();
        bytes[35] = self.execution_mode.to_u8();
        bytes[36..40].copy_from_slice(&self.splitter_count.to_le_bytes());
        bytes[40..44].copy_from_slice(&self.splitter_destination_count.to_le_bytes());
        bytes[44..48].copy_from_slice(&self.external_context_size.to_le_bytes());
        bytes[48..52].copy_from_slice(&self.revision.to_le_bytes());
        bytes
    }

    /// Whether the sample rate is one the renderer accepts (32000 or 48000 Hz).
    #[must_use]
    pub const fn is_sample_rate_valid(&self) -> bool {
        self.sample_rate == 32000 || self.sample_rate == 48000
    }
}

#[cfg(test)]
mod tests {
    use super::{AudioRendererConfiguration, ExecutionMode, RenderingDevice};

    fn sample() -> AudioRendererConfiguration {
        AudioRendererConfiguration {
            sample_rate: 48000,
            sample_count: 240,
            mix_buffer_count: 2,
            sub_mix_buffer_count: 3,
            voice_count: 24,
            sink_count: 1,
            effect_count: 5,
            performance_metric_frames_count: 0,
            voice_drop_enabled: true,
            rendering_device: RenderingDevice::Dsp,
            execution_mode: ExecutionMode::Auto,
            splitter_count: 4,
            splitter_destination_count: 8,
            external_context_size: 0,
            revision: i32::from_le_bytes(*b"REV8"),
        }
    }

    #[test]
    fn size_is_fifty_two_bytes() {
        assert_eq!(AudioRendererConfiguration::SIZE, 52);
        assert_eq!(sample().to_bytes().len(), 52);
    }

    #[test]
    fn round_trips_through_bytes() {
        let config = sample();
        let parsed = AudioRendererConfiguration::from_bytes(&config.to_bytes());
        assert_eq!(parsed, Some(config));
    }

    #[test]
    fn parses_known_field_offsets() {
        let mut bytes = [0u8; 52];
        bytes[0..4].copy_from_slice(&48000u32.to_le_bytes());
        bytes[16..20].copy_from_slice(&24u32.to_le_bytes()); // voice_count
        bytes[32] = 1; // voice_drop_enabled
        bytes[34] = 1; // rendering_device = Cpu
        bytes[35] = 1; // execution_mode = Manual
        bytes[36..40].copy_from_slice(&4u32.to_le_bytes()); // splitter_count
        bytes[48..52].copy_from_slice(&7i32.to_le_bytes()); // revision

        let config = AudioRendererConfiguration::from_bytes(&bytes).unwrap();
        assert_eq!(config.sample_rate, 48000);
        assert_eq!(config.voice_count, 24);
        assert!(config.voice_drop_enabled);
        assert_eq!(config.rendering_device, RenderingDevice::Cpu);
        assert_eq!(config.execution_mode, ExecutionMode::Manual);
        assert_eq!(config.splitter_count, 4);
        assert_eq!(config.revision, 7);
        assert!(config.is_sample_rate_valid());
    }

    #[test]
    fn rejects_short_buffers_and_unknown_enums() {
        // Too short.
        assert_eq!(AudioRendererConfiguration::from_bytes(&[0u8; 51]), None);
        // Unknown rendering-device byte.
        let mut bytes = sample().to_bytes();
        bytes[34] = 9;
        assert_eq!(AudioRendererConfiguration::from_bytes(&bytes), None);
        // Unknown execution-mode byte.
        let mut bytes = sample().to_bytes();
        bytes[35] = 9;
        assert_eq!(AudioRendererConfiguration::from_bytes(&bytes), None);
    }

    #[test]
    fn sample_rate_validity() {
        let mut config = sample();
        assert!(config.is_sample_rate_valid());
        config.sample_rate = 32000;
        assert!(config.is_sample_rate_valid());
        config.sample_rate = 44100;
        assert!(!config.is_sample_rate_valid());
    }
}
