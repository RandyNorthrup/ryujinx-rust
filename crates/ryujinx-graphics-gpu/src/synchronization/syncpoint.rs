// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use super::SyncpointWaiterHandle;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// A GPU hardware syncpoint.
///
/// Tracks a monotonically incrementing value and fires callbacks when
/// registered thresholds are reached.
pub struct Syncpoint {
    /// Syncpoint ID.
    pub id: u32,
    value: AtomicU32,
    waiters: Mutex<Vec<SyncpointWaiterHandle>>,
}

impl Syncpoint {
    /// Creates a new syncpoint with the given ID.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self {
            id,
            value: AtomicU32::new(0),
            waiters: Mutex::new(Vec::new()),
        }
    }

    /// Returns the current syncpoint value.
    #[must_use]
    pub fn value(&self) -> u32 {
        self.value.load(Ordering::Acquire)
    }

    /// Registers a callback that fires when `threshold` is reached.
    ///
    /// Returns `None` if already past threshold (callback is called immediately).
    pub fn register_callback(
        &self,
        threshold: u32,
        callback: Arc<dyn Fn(Option<&SyncpointWaiterHandle>) + Send + Sync>,
    ) -> Option<usize> {
        let mut waiters = self
            .waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if self.value() >= threshold {
            callback(None);
            return None;
        }

        let handle = SyncpointWaiterHandle {
            threshold,
            callback,
        };
        waiters.push(handle);
        Some(waiters.len() - 1)
    }

    /// Removes a waiter by index.
    pub fn unregister_callback(&self, index: usize) {
        let mut waiters = self
            .waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if index < waiters.len() {
            waiters.swap_remove(index);
        }
    }

    /// Increments the syncpoint value and fires any expired waiters.
    ///
    /// Returns the new value.
    pub fn increment(&self) -> u32 {
        let current = self.value.fetch_add(1, Ordering::AcqRel) + 1;

        // Collect expired waiters outside the lock to avoid deadlocks.
        let expired: Vec<SyncpointWaiterHandle> = {
            let mut waiters = self
                .waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut i = 0;
            let mut expired = Vec::new();
            while i < waiters.len() {
                if current >= waiters[i].threshold {
                    expired.push(waiters.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            expired
        };

        for waiter in &expired {
            (waiter.callback)(Some(waiter));
        }

        current
    }
}
