// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shared helpers for the VIC surface reader/writer. Port of C#
//! `Ryujinx.Graphics.Vic.Image.SurfaceCommon`.
//!
//! VIC stores each component in a 16-bit value but only the low 10 bits are
//! significant. Reading upsamples an 8-bit guest sample to 10-bit (`<< 2`);
//! writing downsamples back (`>> 2`). Plane rows are padded to a 256-byte pitch.

/// The row pitch in bytes for `width` pixels at `bytes_per_pixel`: the byte width
/// aligned up to 256. Port of `GetPitch`.
#[must_use]
pub const fn pitch(width: usize, bytes_per_pixel: usize) -> usize {
    (width * bytes_per_pixel).next_multiple_of(256)
}

/// Upsamples an 8-bit guest sample to the VIC's 10-bit internal value.
#[must_use]
pub const fn upsample(value: u8) -> u16 {
    (value as u16) << 2
}

/// Downsamples a 10-bit internal value back to an 8-bit guest sample (the C#
/// `(byte)(value >> 2)` keeps the low 8 bits).
#[must_use]
pub fn downsample(value: u16) -> u8 {
    u8::try_from((value >> 2) & 0xff).expect("masked to 8 bits")
}

#[cfg(test)]
mod tests {
    use super::{downsample, pitch, upsample};

    #[test]
    fn pitch_aligns_to_256() {
        assert_eq!(pitch(64, 4), 256); // 256 already aligned
        assert_eq!(pitch(64, 1), 256); // 64 -> 256
        assert_eq!(pitch(100, 4), 512); // 400 -> 512
    }

    #[test]
    fn upsample_downsample_round_trip() {
        for v in 0u8..=255 {
            assert_eq!(downsample(upsample(v)), v);
        }
        assert_eq!(upsample(0x40), 0x100);
        assert_eq!(downsample(0x3ff), 0xff);
    }
}
