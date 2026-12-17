// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The web-browser applet. Port of C#
//! `Ryujinx.HLE.HOS.Applets.Browser.BrowserApplet`.
//!
//! The system launches this applet for web/shop/share/offline pages. Headless,
//! there is no browser UI, so it immediately reports that the user closed the
//! page with the exit button. It pops the common arguments and the web argument
//! header (to read the `ShimKind`), then pushes either the newer TLV response or
//! the older fixed `WebCommonReturnValue`, chosen by applet version + shim kind.

use super::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
use super::common_arguments::CommonArguments;
use super::session::AppletSession;

/// `ShimKind` -- the web-applet variant (the input `WebArgHeader.ShimKind`).
/// Port of C# `ShimKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ShimKind {
    /// The eShop.
    Shop = 1,
    /// Login.
    Login = 2,
    /// Offline (local HTML) pages.
    Offline = 3,
    /// Social-media share.
    Share = 4,
    /// A general web page.
    Web = 5,
    /// Wi-Fi setup.
    Wifi = 6,
    /// Online lobby.
    Lobby = 7,
}

impl ShimKind {
    /// Maps the raw `ShimKind` value, or `None` if unknown.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        let kind = match value {
            1 => Self::Shop,
            2 => Self::Login,
            3 => Self::Offline,
            4 => Self::Share,
            5 => Self::Web,
            6 => Self::Wifi,
            7 => Self::Lobby,
            _ => return None,
        };
        Some(kind)
    }
}

/// `WebExitReason::ExitButton` -- the page was closed with the exit button.
const EXIT_REASON_EXIT_BUTTON: u32 = 0;
/// `BrowserOutputType::ExitReason` -- the TLV type for the exit reason.
const OUTPUT_TYPE_EXIT_REASON: u16 = 0x1;
/// Size of the newer TLV response (padded).
const NEW_RESPONSE_SIZE: usize = 0x2000;
/// Size of the older `WebCommonReturnValue` (`ExitReason` + pad + 4096-byte URL
/// + URL size).
const OLD_RESPONSE_SIZE: usize = 4 + 4 + 4096 + 8;

/// The web-browser applet.
pub struct BrowserApplet {
    state_changed: AppletStateChangedEvent,
}

impl BrowserApplet {
    /// Creates a browser applet.
    #[must_use]
    pub const fn new(state_changed: AppletStateChangedEvent) -> Self {
        Self { state_changed }
    }
}

impl IApplet for BrowserApplet {
    fn start(&mut self, normal: &AppletSession, _interactive: &AppletSession) -> u32 {
        let applet_version = normal
            .pop()
            .and_then(|bytes| CommonArguments::from_bytes(&bytes))
            .map_or(0, |args| args.applet_version);
        let web_args = normal.pop().unwrap_or_default();
        let shim_kind = parse_shim_kind(&web_args);

        let response = if uses_new_format(applet_version, shim_kind) {
            build_response_new(shim_kind.unwrap_or(ShimKind::Web))
        } else {
            build_response_old()
        };
        normal.push(response);
        self.state_changed.signal();
        RESULT_SUCCESS
    }
}

/// Reads the `ShimKind` from the `WebArgHeader` (`Count` u16, padding u16, then
/// the `ShimKind` u32 at offset 4).
fn parse_shim_kind(web_args: &[u8]) -> Option<ShimKind> {
    let raw = web_args.get(4..8)?;
    ShimKind::from_u32(u32::from_le_bytes(raw.try_into().ok()?))
}

/// Whether the newer TLV response format applies (port of the C# version/shim
/// check).
const fn uses_new_format(applet_version: u32, shim_kind: Option<ShimKind>) -> bool {
    (applet_version >= 0x8_0000 && matches!(shim_kind, Some(ShimKind::Web)))
        || (applet_version >= 0x3_0000 && matches!(shim_kind, Some(ShimKind::Share)))
}

/// The older fixed `WebCommonReturnValue` with `ExitReason = ExitButton` (all
/// other fields zero).
fn build_response_old() -> Vec<u8> {
    // ExitButton is 0, so the whole structure is zero.
    vec![0u8; OLD_RESPONSE_SIZE]
}

/// The newer response: a `WebArgHeader` (`Count = 1`, `shim`) followed by a
/// single `ExitReason` TLV (the exit button), padded to [`NEW_RESPONSE_SIZE`].
fn build_response_new(shim_kind: ShimKind) -> Vec<u8> {
    let mut response = vec![0u8; NEW_RESPONSE_SIZE];
    // WebArgHeader: Count u16 @0, padding u16 @2, ShimKind u32 @4.
    response[0..2].copy_from_slice(&1u16.to_le_bytes());
    response[4..8].copy_from_slice(&(shim_kind as u32).to_le_bytes());
    // WebArgTLV: Type u16 @8, Size u16 @10, padding u32 @12; then the value @16.
    response[8..10].copy_from_slice(&OUTPUT_TYPE_EXIT_REASON.to_le_bytes());
    response[10..12].copy_from_slice(&4u16.to_le_bytes());
    response[16..20].copy_from_slice(&EXIT_REASON_EXIT_BUTTON.to_le_bytes());
    response
}

#[cfg(test)]
mod tests {
    use super::{
        BrowserApplet, EXIT_REASON_EXIT_BUTTON, NEW_RESPONSE_SIZE, OLD_RESPONSE_SIZE,
        OUTPUT_TYPE_EXIT_REASON, ShimKind,
    };
    use crate::applets::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
    use crate::applets::common_arguments::CommonArguments;
    use crate::applets::session::AppletSession;

    fn web_args(shim_kind: u32) -> Vec<u8> {
        let mut args = vec![0u8; 8];
        args[4..8].copy_from_slice(&shim_kind.to_le_bytes());
        args
    }

    fn run(applet_version: u32, shim_kind: u32) -> Vec<u8> {
        let event = AppletStateChangedEvent::new();
        let mut applet = BrowserApplet::new(event.clone());
        let host = AppletSession::new();
        host.push(
            CommonArguments {
                applet_version,
                ..CommonArguments::default()
            }
            .to_bytes()
            .to_vec(),
        );
        host.push(web_args(shim_kind));
        assert_eq!(
            applet.start(&host.consumer(), &AppletSession::new()),
            RESULT_SUCCESS
        );
        assert!(event.is_signaled());
        host.pop().unwrap()
    }

    #[test]
    fn web_shim_new_version_uses_tlv_response() {
        let response = run(0x8_0000, ShimKind::Web as u32);
        assert_eq!(response.len(), NEW_RESPONSE_SIZE);
        assert_eq!(
            u32::from_le_bytes(response[4..8].try_into().unwrap()),
            ShimKind::Web as u32
        );
        assert_eq!(
            u16::from_le_bytes(response[8..10].try_into().unwrap()),
            OUTPUT_TYPE_EXIT_REASON
        );
        assert_eq!(u16::from_le_bytes(response[10..12].try_into().unwrap()), 4);
        assert_eq!(
            u32::from_le_bytes(response[16..20].try_into().unwrap()),
            EXIT_REASON_EXIT_BUTTON
        );
    }

    #[test]
    fn share_shim_uses_tlv_response_at_lower_version() {
        let response = run(0x3_0000, ShimKind::Share as u32);
        assert_eq!(response.len(), NEW_RESPONSE_SIZE);
        assert_eq!(
            u32::from_le_bytes(response[4..8].try_into().unwrap()),
            ShimKind::Share as u32
        );
    }

    #[test]
    fn old_version_uses_fixed_return_value() {
        // Web shim but below the new-format version threshold.
        let response = run(0x1_0000, ShimKind::Web as u32);
        assert_eq!(response.len(), OLD_RESPONSE_SIZE);
        assert_eq!(
            u32::from_le_bytes(response[0..4].try_into().unwrap()),
            EXIT_REASON_EXIT_BUTTON
        );
    }

    #[test]
    fn unknown_shim_uses_fixed_return_value() {
        let response = run(0x8_0000, 0); // unknown shim
        assert_eq!(response.len(), OLD_RESPONSE_SIZE);
    }
}
