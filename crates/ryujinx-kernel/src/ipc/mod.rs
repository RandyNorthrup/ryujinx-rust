// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Kernel IPC objects (M5.6): ports and sessions and their channel state
//! machine. Corresponds to C# `Ryujinx.HLE.HOS.Kernel.Ipc`.
//!
//! This is the *kernel-side* structure of IPC -- connecting to a named port,
//! accepting sessions, and the request/reply/disconnect lifecycle. The actual
//! HIPC message marshalling (buffer descriptors, domain objects) is the much
//! larger `KServerSession` work, which the plan places in Phase 7 (the HLE IPC
//! framework). Requests here carry an opaque payload token.

use std::collections::VecDeque;

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

use crate::threading::ThreadId;

pub mod buffer_descriptor;
pub mod light_session;

pub use buffer_descriptor::{KBufferDescriptor, KBufferDescriptorTable};
pub use light_session::KLightSession;

/// The connection state of a session or port. Mirrors C# `ChannelState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelState {
    /// Not yet initialised.
    NotInitialized,
    /// Open and usable.
    Open,
    /// The client end has disconnected.
    ClientDisconnected,
    /// The server end has disconnected.
    ServerDisconnected,
}

/// A pending client request on a session. The real HIPC payload (A/B/C/X
/// buffers, handles, domain ids) is marshalled in Phase 7; here it is an opaque
/// token plus the requesting thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KSessionRequest {
    /// The thread that issued the request (woken on reply).
    pub thread: ThreadId,
    /// Opaque request payload token.
    pub data: u64,
}

/// A session: a bidirectional channel between a client and a server.
#[derive(Debug, Clone)]
pub struct KSession {
    /// Channel state.
    pub state: ChannelState,
    requests: VecDeque<KSessionRequest>,
}

impl Default for KSession {
    fn default() -> Self {
        Self::new()
    }
}

impl KSession {
    /// Creates an open session.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: ChannelState::Open,
            requests: VecDeque::new(),
        }
    }

    /// `true` if the session is open.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        matches!(self.state, ChannelState::Open)
    }

    /// Sends a synchronous request from the client.
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_MEM_STATE`] if the session is not open.
    pub fn send_sync_request(&mut self, thread: ThreadId, data: u64) -> Result<(), ResultCode> {
        if !self.is_open() {
            return Err(kernel_result::INVALID_MEM_STATE);
        }
        self.requests.push_back(KSessionRequest { thread, data });
        Ok(())
    }

    /// Server-side: receives the next pending request, if any.
    pub fn receive_request(&mut self) -> Option<KSessionRequest> {
        if self.is_open() {
            self.requests.pop_front()
        } else {
            None
        }
    }

    /// Number of pending (unreceived) requests.
    #[must_use]
    pub fn pending_requests(&self) -> usize {
        self.requests.len()
    }

    /// Marks the client end as disconnected.
    pub const fn disconnect_client(&mut self) {
        self.state = ChannelState::ClientDisconnected;
    }

    /// Marks the server end as disconnected.
    pub const fn disconnect_server(&mut self) {
        self.state = ChannelState::ServerDisconnected;
    }
}

/// A named port: clients connect to it and the server accepts the resulting
/// sessions, up to `max_sessions` active connections.
#[derive(Debug, Clone)]
pub struct KPort {
    /// Maximum number of concurrent sessions.
    pub max_sessions: usize,
    /// Channel state of the port.
    pub state: ChannelState,
    pending: usize,
    active: usize,
}

impl KPort {
    /// Creates an open port allowing `max_sessions` concurrent sessions.
    #[must_use]
    pub const fn new(max_sessions: usize) -> Self {
        Self {
            max_sessions,
            state: ChannelState::Open,
            pending: 0,
            active: 0,
        }
    }

    /// Client-side: requests a connection (queued until the server accepts).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::SESSION_COUNT_EXCEEDED`] if the port is full, or
    /// [`kernel_result::INVALID_MEM_STATE`] if it is not open.
    pub const fn connect(&mut self) -> Result<(), ResultCode> {
        if !matches!(self.state, ChannelState::Open) {
            return Err(kernel_result::INVALID_MEM_STATE);
        }
        if self.pending + self.active >= self.max_sessions {
            return Err(kernel_result::SESSION_COUNT_EXCEEDED);
        }
        self.pending += 1;
        Ok(())
    }

    /// Server-side: accepts the next pending connection, producing a session.
    pub const fn accept(&mut self) -> Option<KSession> {
        if self.pending == 0 {
            return None;
        }
        self.pending -= 1;
        self.active += 1;
        Some(KSession::new())
    }

    /// Notifies the port that an accepted session has closed.
    pub const fn close_session(&mut self) {
        self.active = self.active.saturating_sub(1);
    }

    /// Number of accepted, still-open sessions.
    #[must_use]
    pub const fn active_sessions(&self) -> usize {
        self.active
    }
}

#[cfg(test)]
mod tests {
    use super::{ChannelState, KPort, KSession};

    #[test]
    fn connect_accept_flow() {
        let mut port = KPort::new(2);
        port.connect().unwrap();
        port.connect().unwrap();
        // Third connection exceeds the max.
        assert!(port.connect().is_err());

        let session = port.accept().unwrap();
        assert_eq!(session.state, ChannelState::Open);
        assert_eq!(port.active_sessions(), 1);
        // After one accept a new connection slot frees up.
        port.close_session();
        port.connect().unwrap();
    }

    #[test]
    fn request_reply_lifecycle() {
        let mut session = KSession::new();
        session.send_sync_request(5, 0xABCD).unwrap();
        session.send_sync_request(6, 0x1234).unwrap();
        assert_eq!(session.pending_requests(), 2);

        let req = session.receive_request().unwrap();
        assert_eq!(req.thread, 5);
        assert_eq!(req.data, 0xABCD);
        assert_eq!(session.pending_requests(), 1);
    }

    #[test]
    fn closed_session_rejects_requests() {
        let mut session = KSession::new();
        session.disconnect_server();
        assert!(!session.is_open());
        assert!(session.send_sync_request(1, 0).is_err());
        assert!(session.receive_request().is_none());
    }
}
