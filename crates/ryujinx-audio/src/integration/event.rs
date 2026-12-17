// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A manual-reset event, the Rust analogue of C# `ManualResetEvent`.
//!
//! Used to wake the audio update/mixing loop when a buffer is consumed
//! (`update_required`) and to gate it while paused (`pause`).

use std::time::Duration;

use parking_lot::{Condvar, Mutex};

/// A manual-reset event: once [`set`](ResetEvent::set), it stays signalled until
/// explicitly [`reset`](ResetEvent::reset); all waiters are released while set.
#[derive(Debug)]
pub struct ResetEvent {
    signalled: Mutex<bool>,
    condvar: Condvar,
}

impl ResetEvent {
    /// Creates an event in the given initial signalled state.
    #[must_use]
    pub const fn new(initial: bool) -> Self {
        Self {
            signalled: Mutex::new(initial),
            condvar: Condvar::new(),
        }
    }

    /// Signals the event, releasing every current and future waiter until reset.
    pub fn set(&self) {
        *self.signalled.lock() = true;
        self.condvar.notify_all();
    }

    /// Returns the event to the unsignalled state.
    pub fn reset(&self) {
        *self.signalled.lock() = false;
    }

    /// Returns whether the event is currently signalled.
    #[must_use]
    pub fn is_set(&self) -> bool {
        *self.signalled.lock()
    }

    /// Blocks until the event is signalled.
    pub fn wait(&self) {
        let mut guard = self.signalled.lock();
        while !*guard {
            self.condvar.wait(&mut guard);
        }
    }

    /// Blocks until the event is signalled or `timeout` elapses; returns `true`
    /// if it became signalled within the timeout.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        let mut guard = self.signalled.lock();
        if *guard {
            return true;
        }
        !self.condvar.wait_for(&mut guard, timeout).timed_out() || *guard
    }
}

impl Default for ResetEvent {
    fn default() -> Self {
        Self::new(false)
    }
}

#[cfg(test)]
mod tests {
    use super::ResetEvent;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn set_reset_and_is_set() {
        let event = ResetEvent::new(false);
        assert!(!event.is_set());
        event.set();
        assert!(event.is_set());
        event.wait(); // already set -> returns immediately
        event.reset();
        assert!(!event.is_set());
    }

    #[test]
    fn wait_times_out_when_unsignalled() {
        let event = ResetEvent::new(false);
        assert!(!event.wait_timeout(Duration::from_millis(10)));
    }

    #[test]
    fn set_from_another_thread_wakes_waiter() {
        let event = Arc::new(ResetEvent::new(false));
        let writer = Arc::clone(&event);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            writer.set();
        });
        assert!(event.wait_timeout(Duration::from_secs(5)));
        handle.join().unwrap();
    }
}
