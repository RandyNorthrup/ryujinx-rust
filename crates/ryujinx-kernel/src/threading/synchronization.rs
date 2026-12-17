// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Multi-object wait. Mirrors the core of C# `KSynchronization.WaitFor`.
//!
//! `svcWaitSynchronization` blocks a thread until one of several waitable
//! objects is signalled. If any object is already signalled the wait returns its
//! index immediately; otherwise the thread is registered on every object and
//! blocks until one signals (which returns the thread to runnable).

use super::ThreadId;
use super::event::KReadableEvent;

/// The outcome of a wait over a set of objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitResult {
    /// An object was already signalled; carries its index.
    Signaled(usize),
    /// No object was signalled; the thread is now registered as a waiter.
    Waiting,
}

/// Waits on `objects` for `thread`: returns [`WaitResult::Signaled`] with the
/// index of the first signalled object, or registers `thread` on all of them and
/// returns [`WaitResult::Waiting`].
pub fn wait_synchronization(objects: &mut [&mut KReadableEvent], thread: ThreadId) -> WaitResult {
    if let Some(index) = objects.iter().position(|o| o.is_signaled()) {
        return WaitResult::Signaled(index);
    }
    for object in objects.iter_mut() {
        object.add_waiter(thread);
    }
    WaitResult::Waiting
}

#[cfg(test)]
mod tests {
    use super::{WaitResult, wait_synchronization};
    use crate::threading::event::KReadableEvent;

    #[test]
    fn returns_signaled_index_without_blocking() {
        let mut a = KReadableEvent::new();
        let mut b = KReadableEvent::new();
        b.signal();
        let result = wait_synchronization(&mut [&mut a, &mut b], 1);
        assert_eq!(result, WaitResult::Signaled(1));
        // No waiter registered when an object was already signalled.
        assert_eq!(a.waiter_count(), 0);
    }

    #[test]
    fn blocks_then_wakes_on_signal() {
        let mut a = KReadableEvent::new();
        let mut b = KReadableEvent::new();
        let result = wait_synchronization(&mut [&mut a, &mut b], 7);
        assert_eq!(result, WaitResult::Waiting);
        assert_eq!(a.waiter_count(), 1);
        assert_eq!(b.waiter_count(), 1);

        // Signalling one object wakes the waiting thread.
        let woken = b.signal();
        assert_eq!(woken, vec![7]);
    }
}
