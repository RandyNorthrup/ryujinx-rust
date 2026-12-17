// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host-provided context for creating applets. Port of the parts of the C#
//! `Horizon system` that [`AppletManager`](super::manager::AppletManager) reads
//! when constructing an applet.
//!
//! Applets that present a UI on real hardware (player select, controller
//! support, ...) have no UI here, so the host supplies the outcome they would
//! have produced (e.g. the selected user). This is that injection point.

use super::controller::ControllerSupportOutcome;

/// The host state applets read when they are created.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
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
}

impl AppletContext {
    /// An empty context (no selected user, default controller configuration, no
    /// keyboard text).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            selected_user: None,
            controller_support: ControllerSupportOutcome::DEFAULT,
            keyboard_text: None,
        }
    }

    /// A context that selects `user_id` for the player-select applet.
    #[must_use]
    pub const fn with_selected_user(user_id: u128) -> Self {
        Self {
            selected_user: Some(user_id),
            controller_support: ControllerSupportOutcome::DEFAULT,
            keyboard_text: None,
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
