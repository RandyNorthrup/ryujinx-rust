// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Light sessions. Mirrors C# `KLightSession`/`KLightClientSession`/
//! `KLightServerSession`.
//!
//! A light session is a reduced-overhead IPC channel that exchanges a small,
//! fixed-size register payload instead of full HIPC command buffers. This models
//! the channel state and the fixed message slot; the register transfer itself is
//! driven during SVC handling.

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

use super::ChannelState;

/// Number of 32-bit words in a light-IPC message.
pub const LIGHT_MESSAGE_WORDS: usize = 7;

/// A light session: a client and server endpoint exchanging a fixed message.
#[derive(Debug, Clone)]
pub struct KLightSession {
    /// Channel state.
    pub state: ChannelState,
    /// The in-flight fixed-size message payload.
    message: [u32; LIGHT_MESSAGE_WORDS],
    has_message: bool,
}

impl Default for KLightSession {
    fn default() -> Self {
        Self::new()
    }
}

impl KLightSession {
    /// Creates an open light session.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: ChannelState::Open,
            message: [0; LIGHT_MESSAGE_WORDS],
            has_message: false,
        }
    }

    /// `true` if the session is open.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        matches!(self.state, ChannelState::Open)
    }

    /// Client posts a fixed message to the server.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_STATE`] if the session is not open.
    pub const fn send(&mut self, message: [u32; LIGHT_MESSAGE_WORDS]) -> Result<(), ResultCode> {
        if !self.is_open() {
            return Err(kernel_result::INVALID_STATE);
        }
        self.message = message;
        self.has_message = true;
        Ok(())
    }

    /// Server takes the pending message, if any.
    pub const fn receive(&mut self) -> Option<[u32; LIGHT_MESSAGE_WORDS]> {
        if self.has_message {
            self.has_message = false;
            Some(self.message)
        } else {
            None
        }
    }

    /// Marks the client end disconnected.
    pub const fn disconnect_client(&mut self) {
        self.state = ChannelState::ClientDisconnected;
    }
}

#[cfg(test)]
mod tests {
    use super::KLightSession;

    #[test]
    fn send_receive_fixed_message() {
        let mut session = KLightSession::new();
        let msg = [1, 2, 3, 4, 5, 6, 7];
        session.send(msg).unwrap();
        assert_eq!(session.receive(), Some(msg));
        assert_eq!(session.receive(), None);
    }

    #[test]
    fn closed_session_rejects_send() {
        let mut session = KLightSession::new();
        session.disconnect_client();
        assert!(session.send([0; 7]).is_err());
    }
}
