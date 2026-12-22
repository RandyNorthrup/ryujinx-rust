// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The controller-support applet. Port of C#
//! `Ryujinx.HLE.HOS.Applets.ControllerApplet`.
//!
//! The system launches this applet to configure controllers (player count,
//! styles, single-mode). On hardware it loops `Npads.Validate` behind a UI until
//! a valid configuration is reached; with no UI here the host supplies the
//! outcome ([`ControllerSupportOutcome`]). The applet still parses the request
//! arguments (the private argument's mode, and the support argument's player
//! range / single-mode), shapes the host outcome to that range, and pushes the
//! matching `ControllerSupportResultInfo`.

use super::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
use super::context::ControllerPlayersCallback;
use super::session::AppletSession;

/// `ControllerSupportMode::ShowControllerSupport` -- the only mode that returns a
/// configured result; the strap-guide / firmware-update modes get a plain
/// success response.
const SHOW_CONTROLLER_SUPPORT: u8 = 0;

/// The controller-support outcome the host supplies (there is no UI to drive
/// `Npads.Validate`): how many players were configured and the primary
/// controller's npad id.
///
/// Mirrors what the C# applet derives from the live npad state plus the UI
/// handler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControllerSupportOutcome {
    /// The number of configured players.
    pub player_count: i8,
    /// The primary controller's npad id (`NpadIdType`; `0` = Player 1).
    pub primary_npad_id: u32,
}

impl ControllerSupportOutcome {
    /// A single Player-1 controller (the default headless configuration).
    pub const DEFAULT: Self = Self {
        player_count: 1,
        primary_npad_id: 0,
    };
}

impl Default for ControllerSupportOutcome {
    fn default() -> Self {
        Self::DEFAULT
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    bytes
        .get(offset..offset + 4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
}

/// The controller-support applet.
pub struct ControllerApplet {
    state_changed: AppletStateChangedEvent,
    outcome: ControllerSupportOutcome,
    on_players_configured: Option<ControllerPlayersCallback>,
}

impl ControllerApplet {
    /// Creates a controller applet that returns `outcome` (shaped to the request's
    /// player range) and signals `state_changed` when it completes.
    #[must_use]
    pub const fn new(
        state_changed: AppletStateChangedEvent,
        outcome: ControllerSupportOutcome,
    ) -> Self {
        Self {
            state_changed,
            outcome,
            on_players_configured: None,
        }
    }

    /// Attaches a host callback invoked when the applet commits `player_count`
    /// active controllers (`1..=8`).
    #[must_use]
    pub fn with_on_players_configured(
        mut self,
        callback: Option<ControllerPlayersCallback>,
    ) -> Self {
        self.on_players_configured = callback;
        self
    }

    /// Builds a `ControllerSupportResultInfo` (12 bytes: `PlayerCount` sbyte, 3
    /// padding, `SelectedId` u32, `Result` u32 = success).
    fn build_result(player_count: i8, selected_id: u32) -> Vec<u8> {
        let mut response = Vec::with_capacity(12);
        response.extend_from_slice(&player_count.to_le_bytes()); // PlayerCount (sbyte)
        response.extend_from_slice(&[0u8; 3]); // padding
        response.extend_from_slice(&selected_id.to_le_bytes()); // SelectedId
        response.extend_from_slice(&0u32.to_le_bytes()); // Result (success)
        response
    }
}

impl IApplet for ControllerApplet {
    fn start(&mut self, normal: &AppletSession, _interactive: &AppletSession) -> u32 {
        // Pop the launch parameters (unused) then the private argument.
        let _launch_params = normal.pop();
        let private_arg = normal.pop().unwrap_or_default();

        let arg_size = read_u32(&private_arg, 4);
        let mode = private_arg
            .get(10)
            .copied()
            .unwrap_or(SHOW_CONTROLLER_SUPPORT);
        let npad_style_set = read_u32(&private_arg, 12);
        let npad_joy_hold_type = read_u32(&private_arg, 16);
        tracing::debug!(
            arg_size,
            mode,
            npad_style_set,
            npad_joy_hold_type,
            "ControllerApplet: ArgPrivate"
        );

        if mode != SHOW_CONTROLLER_SUPPORT {
            // Strap-guide / firmware-update modes: a plain success response.
            normal.push(u64::from(RESULT_SUCCESS).to_le_bytes().to_vec());
            self.state_changed.signal();
            return RESULT_SUCCESS;
        }

        // The argument header is the first 7 bytes, identical across the V7 and
        // pre-V7 layouts (only the trailing explain-text differs, and is unused).
        let arg = normal.pop().unwrap_or_default();
        let player_min = i8::from_le_bytes([arg.first().copied().unwrap_or(1)]);
        let player_max = i8::from_le_bytes([arg.get(1).copied().unwrap_or(1)]);
        let single_mode = arg.get(5).copied().unwrap_or(0) != 0;

        // Single mode forces exactly one player regardless of the requested range.
        let (min, max) = if single_mode {
            (1, 1)
        } else {
            (player_min, player_max)
        };
        let player_count = self.outcome.player_count.clamp(min.min(max), min.max(max));
        if let Some(ref cb) = self.on_players_configured {
            let count = u8::try_from(player_count.clamp(1, 8)).unwrap_or(1);
            cb(count);
        }
        // If the game specifically requests Handheld-only style (bit 1 = 0x2),
        // report `NpadIdType::Handheld` (`0x20`) instead of Player 1 (`0`).
        let selected_id = if npad_style_set == (1 << 1) && self.outcome.primary_npad_id == 0 {
            0x20
        } else {
            self.outcome.primary_npad_id
        };

        normal.push(Self::build_result(player_count, selected_id));
        self.state_changed.signal();
        RESULT_SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::{ControllerApplet, ControllerSupportOutcome, SHOW_CONTROLLER_SUPPORT};
    use crate::applets::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
    use crate::applets::session::AppletSession;

    /// A 20-byte `ControllerSupportArgPrivate` with the given `mode` and
    /// `arg_size`.
    fn private_arg(mode: u8, arg_size: u32) -> Vec<u8> {
        let mut bytes = vec![0u8; 20];
        bytes[4..8].copy_from_slice(&arg_size.to_le_bytes());
        bytes[10] = mode;
        bytes
    }

    /// A `ControllerSupportArg` header (player range + single-mode flag).
    fn arg_header(player_min: i8, player_max: i8, single_mode: bool) -> Vec<u8> {
        let mut bytes = vec![0u8; 7];
        bytes[0] = player_min.to_le_bytes()[0];
        bytes[1] = player_max.to_le_bytes()[0];
        bytes[5] = u8::from(single_mode);
        bytes
    }

    fn run(outcome: ControllerSupportOutcome, inputs: &[Vec<u8>]) -> (Vec<u8>, bool) {
        let event = AppletStateChangedEvent::new();
        let mut applet = ControllerApplet::new(event.clone(), outcome);
        let host = AppletSession::new();
        for input in inputs {
            host.push(input.clone());
        }
        assert_eq!(
            applet.start(&host.consumer(), &AppletSession::new()),
            RESULT_SUCCESS
        );
        (host.pop().unwrap_or_default(), event.is_signaled())
    }

    #[test]
    fn non_show_mode_returns_plain_success() {
        // Strap-guide mode (1): launch params + private arg, no support arg.
        let (response, signaled) = run(
            ControllerSupportOutcome::DEFAULT,
            &[vec![], private_arg(1, 0)],
        );
        assert!(signaled);
        assert_eq!(response, 0u64.to_le_bytes());
    }

    #[test]
    fn show_mode_returns_result_info_for_the_default_outcome() {
        let (response, signaled) = run(
            ControllerSupportOutcome::DEFAULT,
            &[
                vec![],
                private_arg(SHOW_CONTROLLER_SUPPORT, 1072),
                arg_header(1, 4, false),
            ],
        );
        assert!(signaled);
        assert_eq!(response.len(), 12);
        assert_eq!(i8::from_le_bytes([response[0]]), 1); // PlayerCount
        assert_eq!(&response[4..8], &0u32.to_le_bytes()); // SelectedId (Player 1)
        assert_eq!(&response[8..12], &0u32.to_le_bytes()); // Result (success)
    }

    #[test]
    fn host_player_count_is_clamped_to_the_requested_range() {
        // The host offers 4 players; the request allows up to 2.
        let outcome = ControllerSupportOutcome {
            player_count: 4,
            primary_npad_id: 3,
        };
        let (response, _) = run(
            outcome,
            &[
                vec![],
                private_arg(SHOW_CONTROLLER_SUPPORT, 540),
                arg_header(1, 2, false),
            ],
        );
        assert_eq!(i8::from_le_bytes([response[0]]), 2); // clamped to player_max
        assert_eq!(&response[4..8], &3u32.to_le_bytes()); // primary npad id passes through
    }

    #[test]
    fn single_mode_forces_one_player() {
        let outcome = ControllerSupportOutcome {
            player_count: 4,
            primary_npad_id: 0,
        };
        let (response, _) = run(
            outcome,
            &[
                vec![],
                private_arg(SHOW_CONTROLLER_SUPPORT, 1072),
                arg_header(2, 4, true),
            ],
        );
        assert_eq!(i8::from_le_bytes([response[0]]), 1); // single mode -> exactly one player
    }
}
