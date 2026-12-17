// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The library-applet interface. Port of C# `Ryujinx.HLE.HOS.Applets.IApplet`.

use super::session::AppletSession;
use crate::sf::event::ServiceEvent;

/// The Horizon success result code.
pub const RESULT_SUCCESS: u32 = 0;

/// A shared signal an applet raises when its state changes.
///
/// Raised when the applet has produced its result; it is backed by a real
/// waitable [`ServiceEvent`], so the host both observes it and hands the guest a
/// handle to the same event (`GetAppletStateChangedEvent`). Port of the C#
/// `IApplet.AppletStateChanged` event.
#[derive(Clone, Default)]
pub struct AppletStateChangedEvent {
    event: ServiceEvent,
}

impl AppletStateChangedEvent {
    /// Creates an unsignaled event.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Raises the signal.
    pub fn signal(&self) {
        self.event.signal();
    }

    /// Whether the signal has been raised.
    #[must_use]
    pub fn is_signaled(&self) -> bool {
        self.event.is_signaled()
    }

    /// Clears the signal.
    pub fn clear(&self) {
        self.event.clear();
    }

    /// The underlying waitable event, for handing the guest a handle to it.
    #[must_use]
    pub fn event(&self) -> ServiceEvent {
        self.event.clone()
    }
}

/// A library applet -- a program the system launches to handle a UI task.
/// Port of C# `IApplet`.
pub trait IApplet: Send {
    /// Starts the applet with its normal and interactive data sessions. Returns
    /// a Horizon result code ([`RESULT_SUCCESS`] on success).
    fn start(&mut self, normal: &AppletSession, interactive: &AppletSession) -> u32;

    /// Called after the host pushes data on the applet's *interactive* channel,
    /// for applets that run a background request/response protocol (e.g. the
    /// inline software keyboard). The pushed data is waiting on `interactive`;
    /// responses are pushed back onto it. The default does nothing.
    fn on_interactive_data(&mut self, normal: &AppletSession, interactive: &AppletSession) {
        let _ = (normal, interactive);
    }

    /// The applet's final result code (default [`RESULT_SUCCESS`]).
    fn get_result(&self) -> u32 {
        RESULT_SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::AppletStateChangedEvent;

    #[test]
    fn state_changed_event_signals_and_clears() {
        let event = AppletStateChangedEvent::new();
        let observer = event.clone();
        assert!(!observer.is_signaled());
        event.signal();
        assert!(observer.is_signaled());
        observer.clear();
        assert!(!event.is_signaled());
    }
}
