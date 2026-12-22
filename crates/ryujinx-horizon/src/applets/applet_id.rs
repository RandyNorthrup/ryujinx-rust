// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Library-applet identifiers. Port of C#
//! `Ryujinx.HLE.HOS.Services.Am.AppletAE.AppletId`.

/// Identifies a library applet (the program the system launches for a UI task
/// such as the software keyboard or player select).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum AppletId {
    /// The foreground application itself.
    Application = 0x01,
    /// The overlay display applet.
    OverlayDisplay = 0x02,
    /// `qlaunch` -- the home menu.
    QLaunch = 0x03,
    /// The starter applet.
    Starter = 0x04,
    /// The authentication applet.
    Auth = 0x0A,
    /// The amiibo settings (cabinet) applet.
    Cabinet = 0x0B,
    /// The controller-configuration applet.
    Controller = 0x0C,
    /// The data-erase applet.
    DataErase = 0x0D,
    /// The error-display applet.
    Error = 0x0E,
    /// The network-connection applet.
    NetConnect = 0x0F,
    /// The player-select applet.
    PlayerSelect = 0x10,
    /// The software-keyboard applet.
    SoftwareKeyboard = 0x11,
    /// The Mii-edit applet.
    MiiEdit = 0x12,
    /// The web-browser applet.
    LibAppletWeb = 0x13,
    /// The shop web applet.
    LibAppletShop = 0x14,
    /// The photo viewer.
    PhotoViewer = 0x15,
    /// The settings applet.
    Settings = 0x16,
    /// The offline web applet.
    LibAppletOff = 0x17,
    /// The whitelisted web applet.
    LibAppletWhitelisted = 0x18,
    /// The authentication web applet.
    LibAppletAuth = 0x19,
    /// The "My Page" applet.
    MyPage = 0x1A,
}

impl AppletId {
    /// Maps a raw applet identifier to an [`AppletId`], or `None` if unknown.
    ///
    /// Also maps Switch 2 (`Ounce`) library applet IDs (`0x0102_0011` /
    /// `0x0101_0011` for keyboard and `0x0100_00XX` for `0x0A..=0x1A`) to
    /// their equivalent [`AppletId`] values.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        let normalized = if value == 0x0102_0011 || value == 0x0101_0011 {
            0x11
        } else if (value & 0xFFFF_FF00) == 0x0100_0000 {
            let low = value & 0xFF;
            if low >= 0x0A && low <= 0x1A {
                low
            } else {
                value
            }
        } else {
            value
        };
        let id = match normalized {
            0x01 => Self::Application,
            0x02 => Self::OverlayDisplay,
            0x03 => Self::QLaunch,
            0x04 => Self::Starter,
            0x0A => Self::Auth,
            0x0B => Self::Cabinet,
            0x0C => Self::Controller,
            0x0D => Self::DataErase,
            0x0E => Self::Error,
            0x0F => Self::NetConnect,
            0x10 => Self::PlayerSelect,
            0x11 => Self::SoftwareKeyboard,
            0x12 => Self::MiiEdit,
            0x13 => Self::LibAppletWeb,
            0x14 => Self::LibAppletShop,
            0x15 => Self::PhotoViewer,
            0x16 => Self::Settings,
            0x17 => Self::LibAppletOff,
            0x18 => Self::LibAppletWhitelisted,
            0x19 => Self::LibAppletAuth,
            0x1A => Self::MyPage,
            _ => return None,
        };
        Some(id)
    }
}

#[cfg(test)]
mod tests {
    use super::AppletId;

    #[test]
    fn round_trips_known_ids() {
        for value in [0x01, 0x03, 0x0E, 0x10, 0x11, 0x1A] {
            assert_eq!(AppletId::from_u32(value).map(|id| id as u32), Some(value));
        }
    }

    #[test]
    fn rejects_unknown_ids() {
        assert_eq!(AppletId::from_u32(0x00), None);
        assert_eq!(AppletId::from_u32(0x05), None); // gap between Starter and Auth
        assert_eq!(AppletId::from_u32(0x1B), None);
    }
}
