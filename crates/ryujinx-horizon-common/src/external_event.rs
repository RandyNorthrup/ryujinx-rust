// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! External event trait.
//!
//! An external event is a simple signal/clear mechanism used for
//! inter-process or inter-thread synchronization in the Horizon OS.
//!
//! Corresponds to C# `Ryujinx.Horizon.Common.IExternalEvent`.

/// A signalable/clearable event object.
pub trait ExternalEvent: Send + Sync {
    /// Signal this event (wake any waiters).
    fn signal(&self);

    /// Clear (reset) this event.
    fn clear(&self);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct MockEvent {
        signaled: AtomicBool,
    }

    impl MockEvent {
        const fn new() -> Self {
            Self {
                signaled: AtomicBool::new(false),
            }
        }
    }

    impl ExternalEvent for MockEvent {
        fn signal(&self) {
            self.signaled.store(true, Ordering::Release);
        }

        fn clear(&self) {
            self.signaled.store(false, Ordering::Release);
        }
    }

    #[test]
    fn signal_and_clear() {
        let event = MockEvent::new();
        assert!(!event.signaled.load(Ordering::Acquire));
        event.signal();
        assert!(event.signaled.load(Ordering::Acquire));
        event.clear();
        assert!(!event.signaled.load(Ordering::Acquire));
    }

    #[test]
    fn trait_is_object_safe() {
        fn _accepts(_e: &dyn ExternalEvent) {}
    }

    #[test]
    fn double_signal_is_idempotent() {
        let event = MockEvent::new();
        event.signal();
        event.signal();
        assert!(event.signaled.load(Ordering::Acquire));
    }

    #[test]
    fn clear_when_already_clear() {
        let event = MockEvent::new();
        event.clear();
        assert!(!event.signaled.load(Ordering::Acquire));
    }

    #[test]
    fn dyn_dispatch() {
        let event = MockEvent::new();
        let dyn_event: &dyn ExternalEvent = &event;
        dyn_event.signal();
        assert!(event.signaled.load(Ordering::Acquire));
        dyn_event.clear();
        assert!(!event.signaled.load(Ordering::Acquire));
    }
}
