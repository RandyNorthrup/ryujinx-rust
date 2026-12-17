// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sample format definition. Mirrors C# `Ryujinx.Audio.Common.SampleFormat`.

/// The encoding of one audio sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum SampleFormat {
    /// Invalid / unset sample format.
    #[default]
    Invalid = 0,
    /// Signed 8-bit PCM. (Switch: unsupported by hardware, defined for parity.)
    PcmInt8 = 1,
    /// Signed 16-bit PCM -- the common Switch format.
    PcmInt16 = 2,
    /// Signed 24-bit PCM. (Unsupported by hardware, defined for parity.)
    PcmInt24 = 3,
    /// Signed 32-bit PCM.
    PcmInt32 = 4,
    /// 32-bit IEEE float PCM.
    PcmFloat = 5,
    /// GC-ADPCM compressed format.
    Adpcm = 6,
}

impl SampleFormat {
    /// The size in bytes of one sample in this format.
    ///
    /// `Adpcm`/`Invalid` have no fixed per-sample size and return `None`.
    /// Mirrors C# `BackendHelper.GetSampleSize`.
    #[must_use]
    pub const fn sample_size(self) -> Option<usize> {
        match self {
            Self::PcmInt8 => Some(1),
            Self::PcmInt16 => Some(2),
            Self::PcmInt24 => Some(3),
            Self::PcmInt32 | Self::PcmFloat => Some(4),
            Self::Invalid | Self::Adpcm => None,
        }
    }

    /// The number of whole frames (per-channel samples) a `data_size`-byte buffer
    /// holds for `channel_count` channels, or `None` for formats without a fixed
    /// sample size or a zero channel count. Mirrors C# `BackendHelper.GetSampleCount`.
    #[must_use]
    pub const fn sample_count(self, channel_count: u32, data_size: usize) -> Option<usize> {
        match self.sample_size() {
            Some(size) if channel_count != 0 => Some(data_size / size / channel_count as usize),
            _ => None,
        }
    }

    /// Builds a `SampleFormat` from its raw on-the-wire byte, or `None` if the
    /// value is not a known format.
    #[must_use]
    pub const fn from_raw(value: u8) -> Option<Self> {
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
}

#[cfg(test)]
mod tests {
    use super::SampleFormat;

    #[test]
    fn sample_sizes_match_hardware() {
        assert_eq!(SampleFormat::PcmInt16.sample_size(), Some(2));
        assert_eq!(SampleFormat::PcmInt32.sample_size(), Some(4));
        assert_eq!(SampleFormat::PcmFloat.sample_size(), Some(4));
        assert_eq!(SampleFormat::PcmInt24.sample_size(), Some(3));
        assert_eq!(SampleFormat::Adpcm.sample_size(), None);
        assert_eq!(SampleFormat::Invalid.sample_size(), None);
    }

    #[test]
    fn sample_count_divides_by_size_and_channels() {
        // 1920 bytes of stereo PCM16 = 1920 / 2 / 2 = 480 frames.
        assert_eq!(SampleFormat::PcmInt16.sample_count(2, 1920), Some(480));
        // Zero channels or sizeless format -> None (no divide by zero).
        assert_eq!(SampleFormat::PcmInt16.sample_count(0, 1920), None);
        assert_eq!(SampleFormat::Adpcm.sample_count(2, 1920), None);
    }

    #[test]
    fn raw_round_trips() {
        for raw in 0u8..=6 {
            assert_eq!(SampleFormat::from_raw(raw).map(|f| f as u8), Some(raw));
        }
        assert_eq!(SampleFormat::from_raw(7), None);
    }
}
