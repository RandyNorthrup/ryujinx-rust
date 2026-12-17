// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Biquad-filter update parameters. Port of C# `BiquadFilterParameter1`
//! (fixed-point) and `BiquadFilterParameter2` (float).
//!
//! Voices and splitter destinations carry biquad-filter coefficients in their
//! update parameters. The original 12-byte version 1 stores the coefficients as
//! Q14 `i16`; version 2 (REV15) stores them as `f32`. The renderer works in
//! float, so version 1 is converted up via [`BiquadFilterParameter1::to_float`]
//! (mirroring C# `BiquadFilterHelper.ToFloatBiquadFilterParameter`).

use super::{read_f32, read_i16};

/// The fixed-point divisor for version-1 coefficients (Q14: `1 << 14`).
const FIXED_POINT_DIVISOR: f32 = 16384.0;

/// Version-1 (fixed-point) biquad-filter parameters. Mirrors C#
/// `BiquadFilterParameter1` (12 bytes, Q14 `i16` coefficients).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BiquadFilterParameter1 {
    /// Whether the filter is active.
    pub enable: bool,
    /// Numerator coefficients `[b0, b1, b2]` (Q14).
    pub numerator: [i16; 3],
    /// Denominator coefficients `[a1, a2]` (Q14; `a0 = 1`).
    pub denominator: [i16; 2],
}

impl BiquadFilterParameter1 {
    /// The packed wire size of the parameter, in bytes.
    pub const SIZE: usize = 12;

    /// Parses the parameter from its packed little-endian wire bytes, or `None`
    /// if the buffer is too short.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            enable: bytes[0] != 0,
            // byte 1 is reserved/padding.
            numerator: [
                read_i16(bytes, 2)?,
                read_i16(bytes, 4)?,
                read_i16(bytes, 6)?,
            ],
            denominator: [read_i16(bytes, 8)?, read_i16(bytes, 10)?],
        })
    }

    /// Serialises the parameter back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0] = u8::from(self.enable);
        // byte 1 stays reserved (0).
        bytes[2..4].copy_from_slice(&self.numerator[0].to_le_bytes());
        bytes[4..6].copy_from_slice(&self.numerator[1].to_le_bytes());
        bytes[6..8].copy_from_slice(&self.numerator[2].to_le_bytes());
        bytes[8..10].copy_from_slice(&self.denominator[0].to_le_bytes());
        bytes[10..12].copy_from_slice(&self.denominator[1].to_le_bytes());
        bytes
    }

    /// Converts the Q14 fixed-point coefficients up to the float version the
    /// renderer uses. Mirrors C# `BiquadFilterHelper.ToFloatBiquadFilterParameter`.
    #[must_use]
    pub fn to_float(self) -> BiquadFilterParameter2 {
        let to_float = |value: i16| f32::from(value) / FIXED_POINT_DIVISOR;
        BiquadFilterParameter2 {
            enable: self.enable,
            numerator: [
                to_float(self.numerator[0]),
                to_float(self.numerator[1]),
                to_float(self.numerator[2]),
            ],
            denominator: [to_float(self.denominator[0]), to_float(self.denominator[1])],
        }
    }
}

/// Version-2 (float) biquad-filter parameters. Mirrors C#
/// `BiquadFilterParameter2` (24 bytes, `f32` coefficients).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BiquadFilterParameter2 {
    /// Whether the filter is active.
    pub enable: bool,
    /// Numerator coefficients `[b0, b1, b2]`.
    pub numerator: [f32; 3],
    /// Denominator coefficients `[a1, a2]` (`a0 = 1`).
    pub denominator: [f32; 2],
}

impl BiquadFilterParameter2 {
    /// The packed wire size of the parameter, in bytes.
    pub const SIZE: usize = 24;

    /// Parses the parameter from its packed little-endian wire bytes, or `None`
    /// if the buffer is too short.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            enable: bytes[0] != 0,
            // bytes 1..4 are reserved/padding.
            numerator: [
                read_f32(bytes, 4)?,
                read_f32(bytes, 8)?,
                read_f32(bytes, 12)?,
            ],
            denominator: [read_f32(bytes, 16)?, read_f32(bytes, 20)?],
        })
    }

    /// Serialises the parameter back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0] = u8::from(self.enable);
        // bytes 1..4 stay reserved (0).
        bytes[4..8].copy_from_slice(&self.numerator[0].to_le_bytes());
        bytes[8..12].copy_from_slice(&self.numerator[1].to_le_bytes());
        bytes[12..16].copy_from_slice(&self.numerator[2].to_le_bytes());
        bytes[16..20].copy_from_slice(&self.denominator[0].to_le_bytes());
        bytes[20..24].copy_from_slice(&self.denominator[1].to_le_bytes());
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{BiquadFilterParameter1, BiquadFilterParameter2};

    #[test]
    fn v1_size_round_trip_and_offsets() {
        assert_eq!(BiquadFilterParameter1::SIZE, 12);
        let param = BiquadFilterParameter1 {
            enable: true,
            numerator: [100, -200, 300],
            denominator: [-400, 500],
        };
        assert_eq!(
            BiquadFilterParameter1::from_bytes(&param.to_bytes()),
            Some(param)
        );

        let mut bytes = [0u8; 12];
        bytes[0] = 1;
        bytes[2..4].copy_from_slice(&100i16.to_le_bytes());
        bytes[8..10].copy_from_slice(&(-400i16).to_le_bytes());
        let parsed = BiquadFilterParameter1::from_bytes(&bytes).unwrap();
        assert!(parsed.enable);
        assert_eq!(parsed.numerator[0], 100);
        assert_eq!(parsed.denominator[0], -400);
    }

    #[test]
    fn v1_to_float_uses_q14() {
        let param = BiquadFilterParameter1 {
            enable: true,
            numerator: [16384, -16384, 8192], // 1.0, -1.0, 0.5
            denominator: [16384, 0],          // 1.0, 0.0
        };
        let expected = BiquadFilterParameter2 {
            enable: true,
            numerator: [1.0, -1.0, 0.5],
            denominator: [1.0, 0.0],
        };
        assert_eq!(param.to_float(), expected);
    }

    #[test]
    fn v2_size_round_trip_and_offsets() {
        assert_eq!(BiquadFilterParameter2::SIZE, 24);
        let param = BiquadFilterParameter2 {
            enable: true,
            numerator: [0.5, -0.25, 0.125],
            denominator: [-0.75, 0.0625],
        };
        assert_eq!(
            BiquadFilterParameter2::from_bytes(&param.to_bytes()),
            Some(param)
        );

        let mut bytes = [0u8; 24];
        bytes[0] = 1;
        bytes[4..8].copy_from_slice(&0.5f32.to_le_bytes());
        bytes[16..20].copy_from_slice(&(-0.75f32).to_le_bytes());
        let parsed = BiquadFilterParameter2::from_bytes(&bytes).unwrap();
        assert!(parsed.enable);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} != {b}");
        approx(parsed.numerator[0], 0.5);
        approx(parsed.denominator[0], -0.75);
    }

    #[test]
    fn rejects_short_buffers() {
        assert_eq!(BiquadFilterParameter1::from_bytes(&[0u8; 11]), None);
        assert_eq!(BiquadFilterParameter2::from_bytes(&[0u8; 23]), None);
    }
}
