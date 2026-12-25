// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Events and their waitable readable half. Mirrors C# `KEvent`/
//! `KReadableEvent`/`KWritableEvent`.
//!
//! A `KReadableEvent` is a manual-reset waitable: signalling latches it and
//! wakes every waiting thread; clearing un-latches it. Threads that wait on an
//! already-signalled event return immediately. Signalling returns the ids of the
//! threads to wake so the caller (the kernel) can make them runnable -- in C#
//! this goes through `KSynchronization.SignalObject`/the scheduler.

use std::sync::Arc;

use super::ThreadId;

/// Host callback invoked whenever a [`KReadableEvent`] transitions from
/// unsignalled to signalled so parked `svcWaitSynchronization` threads wake
/// immediately instead of waiting for a periodic poll tick.
pub type EventSignalHook = Arc<dyn Fn() + Send + Sync>;

/// The readable (waitable) half of an event.
#[derive(Clone, Default)]
pub struct KReadableEvent {
    signaled: bool,
    waiters: Vec<ThreadId>,
    on_signal: Option<EventSignalHook>,
    /// Secondary host-side listener invoked when the guest signals this event
    /// via `svcSignalEvent` (e.g. Switch 2 GSV syncpoint shared-memory doorbell).
    /// Kept separate from `on_signal` so `KernelContext::set_event_signal_hook`
    /// never overwrites it.
    on_guest_signal: Option<EventSignalHook>,
}

impl std::fmt::Debug for KReadableEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KReadableEvent")
            .field("signaled", &self.signaled)
            .field("waiters", &self.waiters)
            .field("has_hook", &self.on_signal.is_some())
            .field("has_guest_hook", &self.on_guest_signal.is_some())
            .finish()
    }
}

impl KReadableEvent {
    /// Creates an unsignalled event.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            signaled: false,
            waiters: Vec::new(),
            on_signal: None,
            on_guest_signal: None,
        }
    }

    /// Attaches a host-side wake callback invoked when this event transitions
    /// from unsignalled to signalled.
    pub fn set_on_signal(&mut self, hook: EventSignalHook) {
        self.on_signal = Some(hook);
    }

    /// Attaches a secondary host-side listener invoked whenever the guest
    /// signals this event via `svcSignalEvent` (not overwritten by
    /// [`Self::set_on_signal`]).
    pub fn set_on_guest_signal(&mut self, hook: EventSignalHook) {
        self.on_guest_signal = Some(hook);
    }

    /// `true` if the event is currently signalled.
    #[must_use]
    pub const fn is_signaled(&self) -> bool {
        self.signaled
    }

    /// Signals the event, returning the threads to wake (empty if it was already
    /// signalled) together with any attached wake hook so the caller can invoke
    /// the hook after dropping the event lock.
    pub fn signal_with_hook(&mut self) -> (Vec<ThreadId>, Option<EventSignalHook>) {
        if self.signaled {
            return (Vec::new(), None);
        }
        self.signaled = true;
        (std::mem::take(&mut self.waiters), self.on_signal.clone())
    }

    /// Signals the event from a host thread, which cannot reschedule guest
    /// threads itself, returning the wake hook only when a thread is parked on
    /// the event.
    ///
    /// Waiters stay registered until the kernel delivers the wake, so an event
    /// cleared before that delivery still fires the hook on its next signal.
    pub fn signal_from_host(&mut self) -> Option<EventSignalHook> {
        if self.signaled {
            return None;
        }
        self.signaled = true;
        if self.waiters.is_empty() {
            None
        } else {
            self.on_signal.clone()
        }
    }

    /// Signals the event from a guest `svcSignalEvent`, returning threads to
    /// wake, the coordinator wake hook (if newly transitioned), and the
    /// guest-signal doorbell listener (always returned if installed so back-to-back
    /// doorbells are never missed).
    pub fn signal_from_guest(
        &mut self,
    ) -> (
        Vec<ThreadId>,
        Option<EventSignalHook>,
        Option<EventSignalHook>,
    ) {
        let (waiters, wake_hook) = self.signal_with_hook();
        (waiters, wake_hook, self.on_guest_signal.clone())
    }

    /// Signals the event, returning the threads to wake (empty if it was already
    /// signalled).
    pub fn signal(&mut self) -> Vec<ThreadId> {
        let (waiters, hook) = self.signal_with_hook();
        if let Some(wake) = hook {
            wake();
        }
        waiters
    }

    /// Clears (un-signals) the event.
    pub const fn clear(&mut self) {
        self.signaled = false;
    }

    /// Clears the event if it was signalled, returning whether it was.
    pub const fn clear_if_signaled(&mut self) -> bool {
        let was = self.signaled;
        self.signaled = false;
        was
    }

    /// Registers `thread` as waiting on this event.
    pub fn add_waiter(&mut self, thread: ThreadId) {
        self.waiters.push(thread);
    }

    /// Removes `thread` from the waiter list. A completed multi-object wait
    /// deregisters from the objects that did not signal (and a timed-out wait
    /// from all of them), so a later signal does not wake a thread that is no
    /// longer waiting.
    pub fn remove_waiter(&mut self, thread: ThreadId) {
        self.waiters.retain(|&t| t != thread);
    }

    /// Number of threads currently waiting.
    #[must_use]
    pub fn waiter_count(&self) -> usize {
        self.waiters.len()
    }

    /// Whether `thread` is currently registered as a waiter on this event.
    #[must_use]
    pub fn has_waiter(&self, thread: ThreadId) -> bool {
        self.waiters.contains(&thread)
    }
}

/// An event: a readable (waitable) half signalled through its writable half.
#[derive(Debug, Clone, Default)]
pub struct KEvent {
    /// The readable/waitable half.
    pub readable: KReadableEvent,
}

impl KEvent {
    /// Creates an unsignalled event.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            readable: KReadableEvent::new(),
        }
    }

    /// Signals the event (the writable-half operation), returning threads to
    /// wake.
    pub fn signal(&mut self) -> Vec<ThreadId> {
        self.readable.signal()
    }

    /// Clears the event.
    pub const fn clear(&mut self) {
        self.readable.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::{KEvent, KReadableEvent};

    #[test]
    fn signal_wakes_registered_waiters() {
        let mut event = KReadableEvent::new();
        assert!(!event.is_signaled());
        event.add_waiter(10);
        event.add_waiter(11);
        assert_eq!(event.waiter_count(), 2);

        let woken = event.signal();
        assert!(event.is_signaled());
        assert_eq!(woken, vec![10, 11]);
        assert_eq!(event.waiter_count(), 0);
    }

    #[test]
    fn signal_when_already_signaled_wakes_nobody() {
        let mut event = KReadableEvent::new();
        assert_eq!(event.signal(), Vec::<u32>::new());
        assert_eq!(event.signal(), Vec::<u32>::new());
        assert!(event.is_signaled());
    }

    #[test]
    fn host_signal_wakes_only_when_a_thread_waits() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let wakes = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&wakes);
        let mut event = KReadableEvent::new();
        event.set_on_signal(Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        }));
        let signal = |event: &mut KReadableEvent| {
            if let Some(wake) = event.signal_from_host() {
                wake();
            }
        };

        signal(&mut event);
        assert!(event.is_signaled());
        assert_eq!(wakes.load(Ordering::Relaxed), 0, "nobody to wake");

        // The waiter survives a signal that is cleared before the kernel
        // delivers it, so the next signal still wakes.
        event.clear();
        event.add_waiter(3);
        signal(&mut event);
        signal(&mut event);
        assert_eq!(wakes.load(Ordering::Relaxed), 1, "latched: one transition");
        event.clear();
        signal(&mut event);
        assert_eq!(wakes.load(Ordering::Relaxed), 2);
        assert!(event.has_waiter(3));
    }

    #[test]
    fn clear_resets_signal() {
        let mut event = KEvent::new();
        event.signal();
        assert!(event.readable.is_signaled());
        event.clear();
        assert!(!event.readable.is_signaled());
        assert!(!event.readable.clear_if_signaled());
    }
}
