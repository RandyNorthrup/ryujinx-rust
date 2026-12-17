// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The common argument header every library applet receives. Port of C#
//! `Ryujinx.HLE.HOS.Applets.CommonArguments` (`LayoutKind.Sequential, Pack = 8`).

/// Size in bytes of the serialized [`CommonArguments`] (`Pack = 8`: the `u64`
/// `system_ticks` is 8-aligned, so the `bool` at offset 16 is followed by 7
/// padding bytes).
pub const COMMON_ARGUMENTS_SIZE: usize = 0x20;

const OFFSET_VERSION: usize = 0x00;
const OFFSET_STRUCTURE_SIZE: usize = 0x04;
const OFFSET_APPLET_VERSION: usize = 0x08;
const OFFSET_THEME_COLOR: usize = 0x0C;
const OFFSET_PLAY_STARTUP_SOUND: usize = 0x10;
const OFFSET_SYSTEM_TICKS: usize = 0x18;

/// The header passed to a library applet when it starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CommonArguments {
    /// Argument-structure version.
    pub version: u32,
    /// Size of this structure in bytes.
    pub structure_size: u32,
    /// The applet's version.
    pub applet_version: u32,
    /// The system theme colour.
    pub theme_color: u32,
    /// Whether to play the startup sound.
    pub play_startup_sound: bool,
    /// The system tick count at launch.
    pub system_ticks: u64,
}

impl CommonArguments {
    /// Parses a [`CommonArguments`] from `buf`. Returns `None` if `buf` is
    /// shorter than [`COMMON_ARGUMENTS_SIZE`].
    #[must_use]
    pub fn from_bytes(buf: &[u8]) -> Option<Self> {
        if buf.len() < COMMON_ARGUMENTS_SIZE {
            return None;
        }
        let u32_at =
            |off: usize| u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        let u64_at = |off: usize| {
            u64::from_le_bytes([
                buf[off],
                buf[off + 1],
                buf[off + 2],
                buf[off + 3],
                buf[off + 4],
                buf[off + 5],
                buf[off + 6],
                buf[off + 7],
            ])
        };
        Some(Self {
            version: u32_at(OFFSET_VERSION),
            structure_size: u32_at(OFFSET_STRUCTURE_SIZE),
            applet_version: u32_at(OFFSET_APPLET_VERSION),
            theme_color: u32_at(OFFSET_THEME_COLOR),
            play_startup_sound: buf[OFFSET_PLAY_STARTUP_SOUND] != 0,
            system_ticks: u64_at(OFFSET_SYSTEM_TICKS),
        })
    }

    /// Serializes to a [`COMMON_ARGUMENTS_SIZE`]-byte buffer.
    #[must_use]
    pub fn to_bytes(self) -> [u8; COMMON_ARGUMENTS_SIZE] {
        let mut buf = [0u8; COMMON_ARGUMENTS_SIZE];
        buf[OFFSET_VERSION..OFFSET_VERSION + 4].copy_from_slice(&self.version.to_le_bytes());
        buf[OFFSET_STRUCTURE_SIZE..OFFSET_STRUCTURE_SIZE + 4]
            .copy_from_slice(&self.structure_size.to_le_bytes());
        buf[OFFSET_APPLET_VERSION..OFFSET_APPLET_VERSION + 4]
            .copy_from_slice(&self.applet_version.to_le_bytes());
        buf[OFFSET_THEME_COLOR..OFFSET_THEME_COLOR + 4]
            .copy_from_slice(&self.theme_color.to_le_bytes());
        buf[OFFSET_PLAY_STARTUP_SOUND] = u8::from(self.play_startup_sound);
        buf[OFFSET_SYSTEM_TICKS..OFFSET_SYSTEM_TICKS + 8]
            .copy_from_slice(&self.system_ticks.to_le_bytes());
        buf
    }
}

#[cfg(test)]
mod tests {
    use super::{COMMON_ARGUMENTS_SIZE, CommonArguments, OFFSET_SYSTEM_TICKS};

    #[test]
    fn round_trips_through_bytes() {
        let args = CommonArguments {
            version: 1,
            structure_size: u32::try_from(COMMON_ARGUMENTS_SIZE).unwrap(),
            applet_version: 0x0009_0000,
            theme_color: 3,
            play_startup_sound: true,
            system_ticks: 0x1122_3344_5566_7788,
        };
        let bytes = args.to_bytes();
        assert_eq!(bytes.len(), COMMON_ARGUMENTS_SIZE);
        assert_eq!(CommonArguments::from_bytes(&bytes), Some(args));
    }

    #[test]
    fn system_ticks_is_8_aligned_after_the_bool() {
        let args = CommonArguments {
            system_ticks: 0xAA,
            play_startup_sound: true,
            ..Default::default()
        };
        let bytes = args.to_bytes();
        // The bool sits at 0x10; system_ticks is padded out to 0x18.
        assert_eq!(bytes[0x10], 1);
        assert_eq!(&bytes[0x11..0x18], &[0; 7]);
        assert_eq!(bytes[OFFSET_SYSTEM_TICKS], 0xAA);
    }

    #[test]
    fn rejects_short_buffers() {
        assert!(CommonArguments::from_bytes(&[0u8; COMMON_ARGUMENTS_SIZE - 1]).is_none());
    }
}
