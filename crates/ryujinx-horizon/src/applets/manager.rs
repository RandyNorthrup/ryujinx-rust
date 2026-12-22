// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Creates library applets by id. Port of C#
//! `Ryujinx.HLE.HOS.Applets.AppletManager`.

use super::applet::{AppletStateChangedEvent, IApplet};
use super::applet_id::AppletId;
use super::browser::BrowserApplet;
use super::cabinet::CabinetApplet;
use super::context::AppletContext;
use super::controller::ControllerApplet;
use super::dummy::DummyApplet;
use super::error::ErrorApplet;
use super::player_select::PlayerSelectApplet;
use super::software_keyboard::SoftwareKeyboardApplet;

/// Lightweight `MiiEdit` library applet (`AppletId::MiiEdit = 0x12`) returning
/// a valid `0x60`-byte `MiiEditAppletOutput` with a well-formed default `CharInfo`.
struct MiiEditApplet {
    state_changed: AppletStateChangedEvent,
}

impl IApplet for MiiEditApplet {
    fn start(
        &mut self,
        normal: &super::session::AppletSession,
        _interactive: &super::session::AppletSession,
    ) -> u32 {
        // Consume launch parameters + input arguments.
        let _launch = normal.pop();
        let _input = normal.pop();
        let mut out = vec![0u8; 0x60];
        // Result (u32 @ 0) = 0 (Success).
        // CharInfo starts at offset 4 (0x58 bytes):
        // CreateId (16 bytes @ 4..20): valid non-zero UUID.
        out[4..20].copy_from_slice(&[
            0x53, 0x57, 0x49, 0x54, 0x43, 0x48, 0x45, 0x4D, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x01,
        ]);
        // UTF-16LE nickname at CharInfo+0x10 (offset 20): "SwitchEmu"
        for (i, unit) in "SwitchEmu".encode_utf16().enumerate() {
            let off = 20 + i * 2;
            out[off..off + 2].copy_from_slice(&unit.to_le_bytes());
        }
        // Default valid facial proportions so `CharInfo::Verify()` passes:
        out[4 + 0x29] = 64; // height
        out[4 + 0x2A] = 64; // build
        out[4 + 0x2C] = 1; // hair_type
        out[4 + 0x2F] = 1; // eye_type
        out[4 + 0x33] = 4; // eye_scale
        out[4 + 0x34] = 3; // eye_aspect
        out[4 + 0x35] = 4; // eye_rotate
        out[4 + 0x36] = 2; // eye_x
        out[4 + 0x37] = 12; // eye_y
        out[4 + 0x3C] = 4; // eyebrow_scale
        out[4 + 0x3D] = 3; // eyebrow_aspect
        out[4 + 0x3E] = 6; // eyebrow_rotate
        out[4 + 0x3F] = 2; // eyebrow_x
        out[4 + 0x40] = 10; // eyebrow_y
        out[4 + 0x42] = 4; // nose_scale
        out[4 + 0x43] = 9; // nose_y
        out[4 + 0x45] = 4; // mouth_scale
        out[4 + 0x46] = 3; // mouth_aspect
        out[4 + 0x47] = 13; // mouth_y
        normal.push(out);
        self.state_changed.signal();
        super::applet::RESULT_SUCCESS
    }
}

/// Creates library applets.
pub struct AppletManager;

impl AppletManager {
    /// Creates the applet for `applet_id`, signalling `state_changed` when it
    /// completes and reading any host state from `context`. Applet ids without a
    /// concrete implementation fall back to the [`DummyApplet`] (matching
    /// upstream).
    #[must_use]
    pub fn create(
        applet_id: AppletId,
        state_changed: AppletStateChangedEvent,
        context: &AppletContext,
    ) -> Box<dyn IApplet> {
        match applet_id {
            AppletId::Error => Box::new(ErrorApplet::new(state_changed)),
            AppletId::PlayerSelect => Box::new(PlayerSelectApplet::new(
                state_changed,
                context.selected_user,
            )),
            AppletId::LibAppletWeb
            | AppletId::LibAppletShop
            | AppletId::LibAppletOff
            | AppletId::LibAppletWhitelisted
            | AppletId::LibAppletAuth => Box::new(BrowserApplet::new(state_changed)),
            AppletId::MiiEdit => Box::new(MiiEditApplet { state_changed }),
            AppletId::Controller => Box::new(
                ControllerApplet::new(state_changed, context.controller_support)
                    .with_on_players_configured(context.on_controller_players.clone()),
            ),
            AppletId::SoftwareKeyboard => Box::new(SoftwareKeyboardApplet::new(
                state_changed,
                context.keyboard_text.clone(),
            )),
            AppletId::Cabinet => Box::new(CabinetApplet::new(state_changed)),
            other => {
                tracing::debug!(applet = ?other, "AppletManager: applet not implemented, using dummy");
                Box::new(DummyApplet::new(state_changed))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AppletManager;
    use crate::applets::applet::AppletStateChangedEvent;
    use crate::applets::applet_id::AppletId;
    use crate::applets::context::AppletContext;
    use crate::applets::session::AppletSession;

    #[test]
    fn unimplemented_id_falls_back_to_dummy() {
        let event = AppletStateChangedEvent::new();
        let mut applet =
            AppletManager::create(AppletId::DataErase, event.clone(), &AppletContext::new());

        let host = AppletSession::new();
        applet.start(&host.consumer(), &AppletSession::new());

        assert!(event.is_signaled());
        // The dummy applet pushes an 8-byte success result.
        assert_eq!(host.pop(), Some(vec![0u8; 8]));
    }

    #[test]
    fn mii_edit_applet_returns_valid_char_info_output() {
        let event = AppletStateChangedEvent::new();
        let mut applet =
            AppletManager::create(AppletId::MiiEdit, event.clone(), &AppletContext::new());
        let host = AppletSession::new();
        host.push(vec![0u8; 0x20]);
        host.push(vec![0u8; 0x100]);
        applet.start(&host.consumer(), &AppletSession::new());
        assert!(event.is_signaled());
        let out = host.pop().expect("MiiEdit output");
        assert_eq!(out.len(), 0x60);
        assert_eq!(&out[0..4], &0u32.to_le_bytes());
        assert_ne!(&out[4..20], &[0u8; 16]);
    }

    #[test]
    fn create_dispatches_error_applet() {
        let event = AppletStateChangedEvent::new();
        let mut applet =
            AppletManager::create(AppletId::Error, event.clone(), &AppletContext::new());

        let host = AppletSession::new();
        host.push(vec![0u8; 0x20]); // common arguments
        host.push(vec![0u8; 8]); // error storage (common-arg header, empty arg)
        applet.start(&host.consumer(), &AppletSession::new());

        assert!(event.is_signaled());
        // The error applet consumes its input and pushes no output (unlike dummy).
        assert!(host.pop().is_none());
    }

    #[test]
    fn create_dispatches_player_select_with_context_user() {
        let event = AppletStateChangedEvent::new();
        let context = AppletContext::with_selected_user(0xAB);
        let mut applet = AppletManager::create(AppletId::PlayerSelect, event.clone(), &context);

        let host = AppletSession::new();
        applet.start(&host.consumer(), &AppletSession::new());

        assert!(event.is_signaled());
        // A selected (non-guest) user -> success (u64 0) then the 16-byte id.
        let response = host.pop().unwrap();
        assert_eq!(&response[0..8], &0u64.to_le_bytes()); // PlayerSelectResult::Success
        assert_eq!(response.len(), 24);
    }

    #[test]
    fn create_dispatches_controller_applet_with_context_outcome() {
        use crate::applets::controller::ControllerSupportOutcome;

        let event = AppletStateChangedEvent::new();
        let context = AppletContext::new().with_controller_support(ControllerSupportOutcome {
            player_count: 2,
            primary_npad_id: 1,
        });
        let mut applet = AppletManager::create(AppletId::Controller, event.clone(), &context);

        let host = AppletSession::new();
        host.push(vec![]); // launch params
        host.push({
            let mut a = vec![0u8; 20];
            a[10] = 0; // ShowControllerSupport
            a
        });
        host.push({
            let mut h = vec![0u8; 7];
            h[0] = 1; // player_count_min
            h[1] = 4; // player_count_max
            h
        });
        applet.start(&host.consumer(), &AppletSession::new());

        assert!(event.is_signaled());
        // The configured result info: 2 players (host outcome within the range),
        // primary npad id 1.
        let response = host.pop().unwrap();
        assert_eq!(response.len(), 12);
        assert_eq!(i8::from_le_bytes([response[0]]), 2);
        assert_eq!(&response[4..8], &1u32.to_le_bytes());
    }

    #[test]
    fn create_dispatches_software_keyboard_with_context_text() {
        let event = AppletStateChangedEvent::new();
        let context = AppletContext::new().with_keyboard_text("Mario".to_owned());
        let mut applet = AppletManager::create(AppletId::SoftwareKeyboard, event.clone(), &context);

        let host = AppletSession::new();
        host.push(vec![]); // launch params
        host.push(vec![0u8; 980]); // a (zeroed) SoftwareKeyboardConfig
        host.push(vec![]); // work buffer
        applet.start(&host.consumer(), &AppletSession::new());

        assert!(event.is_signaled());
        // The standard response: Accept (u32 0) then "Mario" as UTF-16.
        let response = host.pop().unwrap();
        assert_eq!(&response[0..4], &0u32.to_le_bytes());
        let expected: Vec<u8> = "Mario".encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(&response[4..4 + expected.len()], &expected[..]);
    }

    #[test]
    fn create_dispatches_cabinet_applet() {
        let event = AppletStateChangedEvent::new();
        let mut applet =
            AppletManager::create(AppletId::Cabinet, event.clone(), &AppletContext::new());

        let host = AppletSession::new();
        host.push(vec![]); // launch params
        host.push(vec![0u8; 0x1A8]); // StartParamForAmiiboSettings (formatter type 0)
        applet.start(&host.consumer(), &AppletSession::new());

        assert!(event.is_signaled());
        // The amiibo-settings return value: HasRegisterInfo, 0x188 bytes.
        let response = host.pop().unwrap();
        assert_eq!(response.len(), 0x188);
        assert_eq!(response[0], 4); // HasRegisterInfo
    }
}
