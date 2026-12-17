// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The buffer-release event a session signals when buffers complete. The game
//! waits on this (a kernel event in the service layer); the audio core only
//! needs to signal/clear it. Corresponds to C# `IWritableEvent`.

use std::sync::atomic::{AtomicU64, Ordering};

/// A release event the audio session signals when one or more queued buffers
/// finish. The service layer backs this with the kernel event the game waits on.
pub trait ReleaseEvent: Send + Sync {
    /// Signals the event (a buffer was released).
    fn signal(&self);
    /// Clears the event back to the unsignalled state.
    fn clear(&self);
}

/// A trivial [`ReleaseEvent`] that just counts signals -- useful as a default
/// and for tests that assert how often buffers were released.
#[derive(Debug, Default)]
pub struct SignalCounter {
    signals: AtomicU64,
}

impl SignalCounter {
    /// Creates a counter starting at zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            signals: AtomicU64::new(0),
        }
    }

    /// The number of times the event has been signalled.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.signals.load(Ordering::Acquire)
    }
}

impl ReleaseEvent for SignalCounter {
    fn signal(&self) {
        self.signals.fetch_add(1, Ordering::AcqRel);
    }
    fn clear(&self) {
        self.signals.store(0, Ordering::Release);
    }
}
