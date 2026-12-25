// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use super::SyncpointWaiterHandle;
use super::syncpoint::Syncpoint;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};
use std::time::Duration;

/// Maximum number of syncpoints supported by the GM20B.
pub const MAX_HARDWARE_SYNCPOINTS: usize = 192;

/// Receives `(id, value)` whenever a syncpoint advanced.
pub type SyncpointObserver = Arc<dyn Fn(u32, u32) + Send + Sync>;

/// GPU synchronization manager.
///
/// Manages `MAX_HARDWARE_SYNCPOINTS` syncpoints, exposing increment, query,
/// callback registration, and blocking wait operations.
pub struct SynchronizationManager {
    syncpoints: Vec<Syncpoint>,
    /// Observer mirroring the values into guest-visible shared memory.
    shm_observer: RwLock<Option<SyncpointObserver>>,
    /// Lock-free mirror of `shm_observer.is_some()`.
    has_shm_observer: AtomicBool,
}

impl SynchronizationManager {
    /// Creates a new synchronization manager with all syncpoints at zero.
    #[must_use]
    pub fn new() -> Self {
        let syncpoints = (0..MAX_HARDWARE_SYNCPOINTS as u32)
            .map(Syncpoint::new)
            .collect();
        Self {
            syncpoints,
            shm_observer: RwLock::new(None),
            has_shm_observer: AtomicBool::new(false),
        }
    }

    /// Sets (or removes) the observer that gets to see every syncpoint value, no
    /// matter who increments it. It is called with all current values first.
    ///
    /// For an increment, it runs on the incrementing thread before any waiter is
    /// woken up, so that they find the new value wherever it was published. The
    /// values it receives for one syncpoint never go back, but it may see the same
    /// one again. It must not increment syncpoints itself.
    pub fn set_shm_observer(&self, observer: Option<SyncpointObserver>) {
        let is_some = observer.is_some();
        *self
            .shm_observer
            .write()
            .unwrap_or_else(PoisonError::into_inner) = observer;
        self.has_shm_observer.store(is_some, Ordering::Release);
        for syncpoint in &self.syncpoints {
            self.publish(syncpoint);
        }
    }

    /// Reports the value of `syncpoint` to the observer, if there is one.
    #[inline]
    fn publish(&self, syncpoint: &Syncpoint) {
        if !self.has_shm_observer.load(Ordering::Acquire) {
            return;
        }
        let observer = self
            .shm_observer
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(observer) = observer.as_ref() {
            syncpoint.publish_value(|value| observer(syncpoint.id, value));
        }
    }

    /// Increments the syncpoint with the given `id`.
    ///
    /// # Panics
    /// Panics if `id >= MAX_HARDWARE_SYNCPOINTS`.
    // Not `#[must_use]`: frequently called for its increment side effect, with
    // the returned value ignored.
    pub fn increment_syncpoint(&self, id: u32) -> u32 {
        assert!(
            (id as usize) < MAX_HARDWARE_SYNCPOINTS,
            "syncpoint id {id} out of range"
        );
        self.syncpoints[id as usize].increment_and_publish(|syncpoint| self.publish(syncpoint))
    }

    /// Whether the syncpoint with the given `id` reached `threshold`, taking
    /// wrap-around of its value into account.
    ///
    /// # Panics
    /// Panics if `id >= MAX_HARDWARE_SYNCPOINTS`.
    #[must_use]
    pub fn is_syncpoint_reached(&self, id: u32, threshold: u32) -> bool {
        assert!(
            (id as usize) < MAX_HARDWARE_SYNCPOINTS,
            "syncpoint id {id} out of range"
        );
        self.syncpoints[id as usize].is_reached(threshold)
    }

    /// Returns the current value of the syncpoint with the given `id`.
    ///
    /// # Panics
    /// Panics if `id >= MAX_HARDWARE_SYNCPOINTS`.
    #[must_use]
    pub fn get_syncpoint_value(&self, id: u32) -> u32 {
        assert!(
            (id as usize) < MAX_HARDWARE_SYNCPOINTS,
            "syncpoint id {id} out of range"
        );
        self.syncpoints[id as usize].value()
    }

    /// Registers a callback on a syncpoint at a target threshold.
    ///
    /// Returns a token for [`Self::unregister_callback`], or `None` if already
    /// past threshold.
    ///
    /// # Panics
    /// Panics if `id >= MAX_HARDWARE_SYNCPOINTS`.
    pub fn register_callback_on_syncpoint(
        &self,
        id: u32,
        threshold: u32,
        callback: Arc<dyn Fn(Option<&SyncpointWaiterHandle>) + Send + Sync>,
    ) -> Option<u64> {
        assert!(
            (id as usize) < MAX_HARDWARE_SYNCPOINTS,
            "syncpoint id {id} out of range"
        );
        self.syncpoints[id as usize].register_callback(threshold, callback)
    }

    /// Unregisters the callback on a syncpoint that `token` was returned for.
    ///
    /// # Panics
    /// Panics if `id >= MAX_HARDWARE_SYNCPOINTS`.
    pub fn unregister_callback(&self, id: u32, token: u64) {
        assert!(
            (id as usize) < MAX_HARDWARE_SYNCPOINTS,
            "syncpoint id {id} out of range"
        );
        self.syncpoints[id as usize].unregister_callback(token);
    }

    /// Blocks until the syncpoint reaches `threshold` or `timeout` elapses.
    ///
    /// Returns `true` if the wait timed out, `false` if the threshold was
    /// reached (or was already reached).
    ///
    /// # Panics
    /// Panics if `id >= MAX_HARDWARE_SYNCPOINTS`.
    pub fn wait_on_syncpoint(&self, id: u32, threshold: u32, timeout: Duration) -> bool {
        assert!(
            (id as usize) < MAX_HARDWARE_SYNCPOINTS,
            "syncpoint id {id} out of range"
        );

        // Cap infinite timeouts to 1s as the C# impl does (pending GPU channel scheduling).
        let effective_timeout = if timeout.as_nanos() == 0 || timeout > Duration::from_secs(60) {
            Duration::from_secs(1)
        } else {
            timeout
        };

        let pair = Arc::new((Mutex::new(false), Condvar::new()));
        let pair_clone = Arc::clone(&pair);

        let waiter = self.syncpoints[id as usize].register_callback(
            threshold,
            Arc::new(move |_| {
                let (lock, cvar) = &*pair_clone;
                let mut signaled = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *signaled = true;
                cvar.notify_one();
            }),
        );

        let Some(token) = waiter else {
            // Already past threshold.
            return false;
        };

        let (lock, cvar) = &*pair;
        let signaled = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let result = cvar
            .wait_timeout_while(signaled, effective_timeout, |s| !*s)
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if result.1.timed_out() {
            tracing::error!(
                "Wait on syncpoint {id} for threshold {threshold} took more than {}ms, resuming",
                effective_timeout.as_millis()
            );
            self.syncpoints[id as usize].unregister_callback(token);
            true
        } else {
            false
        }
    }
}

impl Default for SynchronizationManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syncpoint_increment_and_value() {
        let mgr = SynchronizationManager::new();
        assert_eq!(mgr.get_syncpoint_value(0), 0);
        assert_eq!(mgr.increment_syncpoint(0), 1);
        assert_eq!(mgr.increment_syncpoint(0), 2);
        assert_eq!(mgr.get_syncpoint_value(0), 2);
    }

    #[test]
    fn syncpoint_callback_fires() {
        let mgr = SynchronizationManager::new();
        let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fired_clone = Arc::clone(&fired);
        mgr.register_callback_on_syncpoint(
            5,
            1,
            Arc::new(move |_| {
                fired_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            }),
        );
        assert!(!fired.load(std::sync::atomic::Ordering::SeqCst));
        mgr.increment_syncpoint(5);
        assert!(fired.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn syncpoint_already_past_threshold() {
        let mgr = SynchronizationManager::new();
        mgr.increment_syncpoint(1);
        let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fired_clone = Arc::clone(&fired);
        let result = mgr.register_callback_on_syncpoint(
            1,
            1,
            Arc::new(move |_| {
                fired_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            }),
        );
        // Already past threshold -> callback fired immediately, returns None.
        assert!(result.is_none());
        assert!(fired.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn shm_observer_sees_new_value_before_waiters_do() {
        let mgr = Arc::new(SynchronizationManager::new());
        mgr.increment_syncpoint(3);

        let mirror: Arc<Mutex<Vec<u32>>> =
            Arc::new(Mutex::new(vec![u32::MAX; MAX_HARDWARE_SYNCPOINTS]));
        let published = Arc::clone(&mirror);
        mgr.set_shm_observer(Some(Arc::new(move |id, value| {
            published.lock().unwrap()[id as usize] = value;
        })));
        assert_eq!(mirror.lock().unwrap()[3], 1, "starts with current values");
        assert_eq!(mirror.lock().unwrap()[4], 0);

        let seen = Arc::new(Mutex::new(None));
        let (waiter_mirror, waiter_seen) = (Arc::clone(&mirror), Arc::clone(&seen));
        mgr.register_callback_on_syncpoint(
            3,
            2,
            Arc::new(move |_| {
                *waiter_seen.lock().unwrap() = Some(waiter_mirror.lock().unwrap()[3]);
            }),
        );
        mgr.increment_syncpoint(3);
        assert_eq!(*seen.lock().unwrap(), Some(2));

        mgr.set_shm_observer(None);
        mgr.increment_syncpoint(3);
        assert_eq!(
            mirror.lock().unwrap()[3],
            2,
            "removed observer is not called"
        );
    }

    #[test]
    fn concurrent_increments_leave_the_final_value_published() {
        let mgr = Arc::new(SynchronizationManager::new());
        let mirror = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let published = Arc::clone(&mirror);
        mgr.set_shm_observer(Some(Arc::new(move |id, value| {
            if id == 7 {
                let previous = published.swap(value, Ordering::SeqCst);
                assert!(previous <= value, "published values never go back");
            }
        })));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..500 {
                        mgr.increment_syncpoint(7);
                    }
                });
            }
        });
        assert_eq!(mirror.load(Ordering::SeqCst), 2000);
    }

    #[test]
    fn wait_on_syncpoint_already_reached() {
        let mgr = SynchronizationManager::new();
        mgr.increment_syncpoint(10);
        // Already past threshold, should return false immediately.
        let timed_out = mgr.wait_on_syncpoint(10, 1, Duration::from_millis(100));
        assert!(!timed_out);
    }

    #[test]
    fn wait_on_syncpoint_with_increment() {
        let mgr = Arc::new(SynchronizationManager::new());
        let mgr2 = Arc::clone(&mgr);

        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            mgr2.increment_syncpoint(20);
        });

        let timed_out = mgr.wait_on_syncpoint(20, 1, Duration::from_secs(5));
        assert!(!timed_out);
        handle.join().unwrap();
    }
}
