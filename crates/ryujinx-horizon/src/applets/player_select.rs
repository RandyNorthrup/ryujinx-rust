// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The player-select (account selection) applet. Port of C#
//! `Ryujinx.HLE.HOS.Applets.PlayerSelectApplet`.
//!
//! The system launches this applet to choose a user account. With no UI, the
//! host supplies the selected user (or `None` if the selection was cancelled);
//! the applet pushes the selection response onto its normal session.

use super::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
use super::session::AppletSession;

/// `PlayerSelectResult` -- the leading `u64` of a selection response. Port of C#
/// `PlayerSelectResult`.
mod selection_result {
    /// A user was selected.
    pub const SUCCESS: u64 = 0;
    /// The selection failed / was cancelled.
    pub const FAILURE: u64 = 2;
}

/// The guest account's user id (`High = 0` at wire bytes `0..8`, `Low = 0x80`
/// at wire bytes `8..16`), stored in the crate-wide [`UserId`] wire-LE `u128`
/// layout (`account`, `am::make_launch_params`, `boot::bind_application`).
///
/// [`UserId`]: crate::services::account::UserId
const GUEST_USER_ID: u128 = 0x80u128 << 64;

/// The player-select applet.
pub struct PlayerSelectApplet {
    state_changed: AppletStateChangedEvent,
    selected_user: Option<u128>,
}

impl PlayerSelectApplet {
    /// Creates a player-select applet that returns `selected_user` (or `None` if
    /// the selection was cancelled).
    #[must_use]
    pub const fn new(state_changed: AppletStateChangedEvent, selected_user: Option<u128>) -> Self {
        Self {
            state_changed,
            selected_user,
        }
    }

    /// Builds the selection response. Port of the C# `BuildResponse` variants.
    fn build_response(&self) -> Vec<u8> {
        match self.selected_user {
            None => selection_result::FAILURE.to_le_bytes().to_vec(),
            // The guest account responds with a single zero byte.
            Some(GUEST_USER_ID) => vec![0u8],
            Some(user_id) => {
                let mut response = selection_result::SUCCESS.to_le_bytes().to_vec();
                response.extend_from_slice(&write_user_id(user_id));
                response
            }
        }
    }
}

impl IApplet for PlayerSelectApplet {
    fn start(&mut self, normal: &AppletSession, _interactive: &AppletSession) -> u32 {
        normal.push(self.build_response());
        self.state_changed.signal();
        RESULT_SUCCESS
    }
}

/// Serializes a user id in the Switch wire layout (`[High LE; Low LE]`),
/// matching `account::AccountService`, `am::make_launch_params`, and
/// `boot::ServiceHost::bind_application` (where `UserId: u128` holds the wire
/// bytes directly in little-endian order).
const fn write_user_id(user_id: u128) -> [u8; 16] {
    user_id.to_le_bytes()
}

#[cfg(test)]
mod tests {
    use super::{GUEST_USER_ID, PlayerSelectApplet, selection_result, write_user_id};
    use crate::applets::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
    use crate::applets::session::AppletSession;

    fn run(selected_user: Option<u128>) -> (Vec<u8>, bool) {
        let event = AppletStateChangedEvent::new();
        let mut applet = PlayerSelectApplet::new(event.clone(), selected_user);
        let host = AppletSession::new();
        assert_eq!(
            applet.start(&host.consumer(), &AppletSession::new()),
            RESULT_SUCCESS
        );
        (host.pop().unwrap_or_default(), event.is_signaled())
    }

    #[test]
    fn selected_user_returns_success_and_id() {
        let user_id = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00u128;
        let (response, signaled) = run(Some(user_id));
        assert!(signaled);
        assert_eq!(&response[0..8], &selection_result::SUCCESS.to_le_bytes());
        assert_eq!(&response[8..24], &write_user_id(user_id));
    }

    #[test]
    fn guest_user_returns_single_zero_byte() {
        let (response, signaled) = run(Some(GUEST_USER_ID));
        assert!(signaled);
        assert_eq!(response, vec![0u8]);
    }

    #[test]
    fn cancelled_selection_returns_failure() {
        let (response, _) = run(None);
        assert_eq!(response, selection_result::FAILURE.to_le_bytes());
    }

    #[test]
    fn user_id_is_high_then_low_little_endian() {
        // High = 0, Low = 0x80 -> 8 zero bytes then 0x80 in the low half.
        let mut expected = [0u8; 16];
        expected[8] = 0x80;
        assert_eq!(write_user_id(GUEST_USER_ID), expected);
    }
}
