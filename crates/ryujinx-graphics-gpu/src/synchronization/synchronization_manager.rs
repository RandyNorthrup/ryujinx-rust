// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use super::SyncpointWaiterHandle;
use super::syncpoint::Syncpoint;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Maximum number of syncpoints supported by the GM20B.
pub const MAX_HARDWARE_SYNCPOINTS: usize = 192;

/// GPU synchronization manager.
///
/// Manages `MAX_HARDWARE_SYNCPOINTS` syncpoints, exposing increment, query,
/// callback registration, and blocking wait operations.
pub struct SynchronizationManager {
    syncpoints: Vec<Syncpoint>,
}

impl SynchronizationManager {
    /// Creates a new synchronization manager with all syncpoints at zero.
    #[must_use]
    pub fn new() -> Self {
        let syncpoints = (0..MAX_HARDWARE_SYNCPOINTS as u32)
            .map(Syncpoint::new)
            .collect();
        Self { syncpoints }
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
        self.syncpoints[id as usize].increment()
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
    /// Returns the waiter index, or `None` if already past threshold.
    ///
    /// # Panics
    /// Panics if `id >= MAX_HARDWARE_SYNCPOINTS`.
    pub fn register_callback_on_syncpoint(
        &self,
        id: u32,
        threshold: u32,
        callback: Arc<dyn Fn(Option<&SyncpointWaiterHandle>) + Send + Sync>,
    ) -> Option<usize> {
        assert!(
            (id as usize) < MAX_HARDWARE_SYNCPOINTS,
            "syncpoint id {id} out of range"
        );
        self.syncpoints[id as usize].register_callback(threshold, callback)
    }

    /// Unregisters a callback on a syncpoint.
    ///
    /// # Panics
    /// Panics if `id >= MAX_HARDWARE_SYNCPOINTS`.
    pub fn unregister_callback(&self, id: u32, waiter_index: usize) {
        assert!(
            (id as usize) < MAX_HARDWARE_SYNCPOINTS,
            "syncpoint id {id} out of range"
        );
        self.syncpoints[id as usize].unregister_callback(waiter_index);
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

        let waiter_index = self.syncpoints[id as usize].register_callback(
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

        if waiter_index.is_none() {
            // Already past threshold.
            return false;
        }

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
            if let Some(idx) = waiter_index {
                self.syncpoints[id as usize].unregister_callback(idx);
            }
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
