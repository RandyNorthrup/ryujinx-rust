// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The fallback applet. Port of C# `Ryujinx.HLE.HOS.Applets.Dummy.DummyApplet`.

use super::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
use super::session::AppletSession;

/// The applet used for unimplemented applet ids: it immediately pushes a success
/// result and signals completion.
pub struct DummyApplet {
    state_changed: AppletStateChangedEvent,
}

impl DummyApplet {
    /// Creates a dummy applet that signals `state_changed` when it completes.
    #[must_use]
    pub const fn new(state_changed: AppletStateChangedEvent) -> Self {
        Self { state_changed }
    }
}

impl IApplet for DummyApplet {
    fn start(&mut self, normal: &AppletSession, _interactive: &AppletSession) -> u32 {
        // Push a success result code (a `u64`) and signal that we are done.
        normal.push(u64::from(RESULT_SUCCESS).to_le_bytes().to_vec());
        self.state_changed.signal();
        RESULT_SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::DummyApplet;
    use crate::applets::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
    use crate::applets::session::AppletSession;

    #[test]
    fn pushes_success_response_and_signals() {
        let event = AppletStateChangedEvent::new();
        let mut applet = DummyApplet::new(event.clone());

        let host = AppletSession::new();
        let applet_session = host.consumer();
        let interactive = AppletSession::new();

        assert_eq!(applet.start(&applet_session, &interactive), RESULT_SUCCESS);
        assert!(event.is_signaled());
        // The host receives a single 8-byte success result.
        assert_eq!(host.pop(), Some(vec![0u8; 8]));
        assert_eq!(applet.get_result(), RESULT_SUCCESS);
    }
}
