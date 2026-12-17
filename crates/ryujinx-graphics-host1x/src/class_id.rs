// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Hardware class IDs for the Tegra Host1x subsystem.

/// Tegra Host1x device class identifiers.
///
/// Each class corresponds to a hardware engine in the Tegra `SoC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ClassId {
    /// Host1x synchronization engine.
    Host1x = 0x01,
    /// MPEG decoder.
    Mpeg = 0x20,
    /// Video encoder (NVENC).
    Nvenc = 0x21,
    /// Video input.
    Vi = 0x30,
    /// Image signal processor A.
    Isp = 0x32,
    /// Image signal processor B.
    Ispb = 0x34,
    /// VI I2C interface.
    Vii2c = 0x36,
    /// Video Image Compositor.
    Vic = 0x5D,
    /// 3D graphics engine.
    Gr3d = 0x60,
    /// GPU (Maxwell).
    Gpu = 0x61,
    /// Security engine A.
    Tsec = 0xE0,
    /// Security engine B.
    Tsecb = 0xE1,
    /// JPEG decoder.
    Nvjpg = 0xC0,
    /// Video decoder (NVDEC).
    Nvdec = 0xF0,
}

impl ClassId {
    /// Try to convert from a raw `u32` value.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0x01 => Some(Self::Host1x),
            0x20 => Some(Self::Mpeg),
            0x21 => Some(Self::Nvenc),
            0x30 => Some(Self::Vi),
            0x32 => Some(Self::Isp),
            0x34 => Some(Self::Ispb),
            0x36 => Some(Self::Vii2c),
            0x5D => Some(Self::Vic),
            0x60 => Some(Self::Gr3d),
            0x61 => Some(Self::Gpu),
            0xE0 => Some(Self::Tsec),
            0xE1 => Some(Self::Tsecb),
            0xC0 => Some(Self::Nvjpg),
            0xF0 => Some(Self::Nvdec),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_id_round_trip() {
        assert_eq!(ClassId::from_u32(0x01), Some(ClassId::Host1x));
        assert_eq!(ClassId::from_u32(0xF0), Some(ClassId::Nvdec));
        assert_eq!(ClassId::from_u32(0x61), Some(ClassId::Gpu));
        assert_eq!(ClassId::from_u32(0xFF), None);
    }
}
