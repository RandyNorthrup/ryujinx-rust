// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host-provided context for creating applets. Port of the parts of the C#
//! `Horizon system` that [`AppletManager`](super::manager::AppletManager) reads
//! when constructing an applet.
//!
//! Applets that present a UI on real hardware (player select, controller
//! support, ...) have no UI here, so the host supplies the outcome they would
//! have produced (e.g. the selected user). This is that injection point.

use std::sync::Arc;

use super::controller::ControllerSupportOutcome;

/// Callback invoked by [`ControllerApplet`](super::controller::ControllerApplet)
/// with the approved player count (`1..=8`) so HID can ensure those player slots
/// are configured and connected before the game reads them.
pub type ControllerPlayersCallback = Arc<dyn Fn(u8) + Send + Sync>;

/// The host state applets read when they are created.
#[derive(Clone, Default)]
pub struct AppletContext {
    /// The user account the host selected (for the player-select applet); `None`
    /// means the selection was cancelled / no user is available.
    pub selected_user: Option<u128>,
    /// The controller configuration the host supplies (for the controller-support
    /// applet).
    pub controller_support: ControllerSupportOutcome,
    /// The text the host "types" into the software keyboard; `None` falls back to
    /// the keyboard's default text.
    pub keyboard_text: Option<String>,
    /// Optional host callback invoked when the controller-support applet
    /// commits `player_count` active players (`1..=8`).
    pub on_controller_players: Option<ControllerPlayersCallback>,
}

impl std::fmt::Debug for AppletContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppletContext")
            .field("selected_user", &self.selected_user)
            .field("controller_support", &self.controller_support)
            .field("keyboard_text", &self.keyboard_text)
            .field(
                "on_controller_players",
                &self.on_controller_players.is_some(),
            )
            .finish()
    }
}

impl PartialEq for AppletContext {
    fn eq(&self, other: &Self) -> bool {
        self.selected_user == other.selected_user
            && self.controller_support == other.controller_support
            && self.keyboard_text == other.keyboard_text
    }
}

impl Eq for AppletContext {}

impl AppletContext {
    /// An empty context (no selected user, default controller configuration, no
    /// keyboard text).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            selected_user: None,
            controller_support: ControllerSupportOutcome::DEFAULT,
            keyboard_text: None,
            on_controller_players: None,
        }
    }

    /// A context that selects `user_id` for the player-select applet.
    #[must_use]
    pub const fn with_selected_user(user_id: u128) -> Self {
        Self {
            selected_user: Some(user_id),
            controller_support: ControllerSupportOutcome::DEFAULT,
            keyboard_text: None,
            on_controller_players: None,
        }
    }

    /// Sets the controller-support outcome for the controller applet.
    #[must_use]
    pub const fn with_controller_support(mut self, outcome: ControllerSupportOutcome) -> Self {
        self.controller_support = outcome;
        self
    }

    /// Sets the text the software keyboard returns.
    #[must_use]
    pub fn with_keyboard_text(mut self, text: String) -> Self {
        self.keyboard_text = Some(text);
        self
    }
}
