// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Real waitable events that services hand to guests.
//!
//! A service exposing an event (audio buffer-release, applet state-changed, ...)
//! holds a [`ServiceEvent`] and signals it host-side. The
//! [`ServerManager`](super::server::ServerManager) registers the event in its
//! handle table and returns a real handle, so a client can observe it -- the HLE
//! analogue of waiting on it through `svcWaitSynchronization`. The underlying
//! object is the kernel's [`KReadableEvent`], so the guest gets a genuine
//! waitable rather than a fake handle.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ryujinx_kernel::threading::event::KReadableEvent;

/// A shared, signallable waitable event handed to a guest as a handle.
///
/// Cloning shares the same underlying event, so the service half (which signals)
/// and the handle-table half (which the client observes) stay in sync.
#[derive(Clone, Default)]
pub struct ServiceEvent {
    inner: Arc<Mutex<KReadableEvent>>,
}

impl ServiceEvent {
    /// Creates a new, unsignalled event.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals the event (latches it; observers see it as ready). The host wake
    /// hook only runs when a guest thread is parked on the event, so periodic
    /// signals nobody waits for (vsync, `audren` ticks) cost one lock.
    pub fn signal(&self) {
        let hook = self.locked().signal_from_host();
        if let Some(wake) = hook {
            wake();
        }
    }

    /// Clears (un-signals) the event.
    pub fn clear(&self) {
        self.locked().clear();
    }

    /// Attaches a host-side listener invoked whenever a guest signals this
    /// event via `svcSignalEvent` (used for Switch 2 GSV doorbell events).
    pub fn set_on_guest_signal(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        self.locked().set_on_guest_signal(hook);
    }

    /// `true` if the event is currently signalled.
    #[must_use]
    pub fn is_signaled(&self) -> bool {
        self.locked().is_signaled()
    }

    /// The shared readable half, for registering this event in a process's kernel
    /// handle table (`KernelContext::register_service_event`) so a guest can wait
    /// on it through `svcWaitSynchronization`. Cloning shares the same event, so a
    /// host-side [`signal`](Self::signal) is observed by the kernel side.
    #[must_use]
    pub fn readable(&self) -> Arc<Mutex<KReadableEvent>> {
        Arc::clone(&self.inner)
    }

    fn locked(&self) -> MutexGuard<'_, KReadableEvent> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl std::fmt::Debug for ServiceEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServiceEvent")
            .field("signaled", &self.is_signaled())
            .finish()
    }
}

impl PartialEq for ServiceEvent {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for ServiceEvent {}

/// The audio sessions notify buffer completion through a
/// [`ryujinx_audio::session::ReleaseEvent`]; backing it with a [`ServiceEvent`]
/// lets the same event be handed to the guest as a real handle.
impl ryujinx_audio::session::ReleaseEvent for ServiceEvent {
    fn signal(&self) {
        Self::signal(self);
    }
    fn clear(&self) {
        self.locked().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::ServiceEvent;

    #[test]
    fn clones_share_the_same_signal() {
        let event = ServiceEvent::new();
        let observer = event.clone();
        assert!(!observer.is_signaled());

        event.signal();
        assert!(observer.is_signaled());

        observer.clear();
        assert!(!event.is_signaled());
    }
}
