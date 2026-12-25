// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use super::SyncpointWaiterHandle;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// A registered waiter and the token that identifies it.
struct Waiter {
    token: u64,
    handle: SyncpointWaiterHandle,
}

/// A GPU hardware syncpoint.
///
/// Tracks a monotonically incrementing value and fires callbacks when
/// registered thresholds are reached. The value wraps around, so thresholds up
/// to half of its range ahead of it count as not reached yet.
pub struct Syncpoint {
    /// Syncpoint ID.
    pub id: u32,
    value: AtomicU32,
    waiters: Mutex<Vec<Waiter>>,
    /// Token of the next waiter. Never reused, unlike positions in `waiters`.
    next_token: AtomicU64,
    /// Keeps values in order while they are published to an observer.
    publish_lock: Mutex<()>,
}

/// Whether a syncpoint at `value` reached `threshold`, wrap-around included.
const fn is_threshold_reached(value: u32, threshold: u32) -> bool {
    value.wrapping_sub(threshold) < 0x8000_0000
}

impl Syncpoint {
    /// Creates a new syncpoint with the given ID.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self {
            id,
            value: AtomicU32::new(0),
            waiters: Mutex::new(Vec::new()),
            next_token: AtomicU64::new(0),
            publish_lock: Mutex::new(()),
        }
    }

    /// Returns the current syncpoint value.
    #[must_use]
    pub fn value(&self) -> u32 {
        self.value.load(Ordering::Acquire)
    }

    /// Whether `threshold` was reached.
    #[must_use]
    pub fn is_reached(&self, threshold: u32) -> bool {
        is_threshold_reached(self.value(), threshold)
    }

    /// Registers a callback that fires when `threshold` is reached.
    ///
    /// Returns a token for [`Self::unregister_callback`], or `None` if already
    /// past threshold (callback is called immediately).
    pub fn register_callback(
        &self,
        threshold: u32,
        callback: Arc<dyn Fn(Option<&SyncpointWaiterHandle>) + Send + Sync>,
    ) -> Option<u64> {
        let mut waiters = self.waiters.lock().unwrap_or_else(PoisonError::into_inner);

        if self.is_reached(threshold) {
            callback(None);
            return None;
        }

        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        waiters.push(Waiter {
            token,
            handle: SyncpointWaiterHandle {
                threshold,
                callback,
            },
        });
        Some(token)
    }

    /// Removes the waiter registered with `token`. Does nothing if it fired or
    /// was removed already.
    pub fn unregister_callback(&self, token: u64) {
        let mut waiters = self.waiters.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(index) = waiters.iter().position(|waiter| waiter.token == token) {
            waiters.swap_remove(index);
        }
    }

    /// Increments the syncpoint value and fires any expired waiters.
    ///
    /// Returns the new value.
    pub fn increment(&self) -> u32 {
        self.increment_and_publish(|_| {})
    }

    /// [`Self::increment`], running `publish` after the value advanced but before
    /// any waiter gets to know about it.
    pub(super) fn increment_and_publish(&self, publish: impl FnOnce(&Self)) -> u32 {
        let current = self.value.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        publish(self);

        // Collect expired waiters outside the lock to avoid deadlocks.
        let expired: Vec<Waiter> = {
            let mut waiters = self.waiters.lock().unwrap_or_else(PoisonError::into_inner);
            let mut i = 0;
            let mut expired = Vec::new();
            while i < waiters.len() {
                if is_threshold_reached(current, waiters[i].handle.threshold) {
                    expired.push(waiters.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            expired
        };

        for waiter in &expired {
            (waiter.handle.callback)(Some(&waiter.handle));
        }

        current
    }

    /// Passes the current value to `observer`, never going back to an older one
    /// even if several threads increment the syncpoint at once.
    pub(super) fn publish_value(&self, observer: impl FnOnce(u32)) {
        let _guard = self
            .publish_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        observer(self.value());
    }

    /// Number of waiters that neither fired nor were unregistered.
    #[cfg(test)]
    fn waiter_count(&self) -> usize {
        self.waiters.lock().unwrap().len()
    }

    /// Sets the value without firing waiters.
    #[cfg(test)]
    pub(super) fn set_value(&self, value: u32) {
        self.value.store(value, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counting(
        counter: &Arc<AtomicU32>,
    ) -> Arc<dyn Fn(Option<&SyncpointWaiterHandle>) + Send + Sync> {
        let counter = Arc::clone(counter);
        Arc::new(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
        })
    }

    #[test]
    fn tokens_stay_valid_while_other_waiters_come_and_go() {
        let syncpoint = Syncpoint::new(0);
        let fired: [Arc<AtomicU32>; 3] = std::array::from_fn(|_| Arc::default());

        syncpoint.register_callback(1, counting(&fired[0])).unwrap();
        let canceled = syncpoint.register_callback(2, counting(&fired[1])).unwrap();
        syncpoint.register_callback(2, counting(&fired[2])).unwrap();

        // Firing the first waiter moves the others around.
        syncpoint.increment();
        syncpoint.unregister_callback(canceled);
        assert_eq!(syncpoint.waiter_count(), 1, "canceled waiter is gone");
        syncpoint.unregister_callback(canceled);
        assert_eq!(syncpoint.waiter_count(), 1, "canceling again is a no-op");

        syncpoint.increment();
        assert_eq!(
            fired.each_ref().map(|f| f.load(Ordering::SeqCst)),
            [1, 0, 1]
        );
        assert_eq!(syncpoint.waiter_count(), 0);
    }

    #[test]
    fn thresholds_work_across_the_wrap_around() {
        let syncpoint = Syncpoint::new(0);
        syncpoint.set_value(0xFFFF_FFFE);
        assert!(syncpoint.is_reached(0xFFFF_FFFE));
        assert!(syncpoint.is_reached(0x9000_0000));
        assert!(!syncpoint.is_reached(0xFFFF_FFFF));

        let fired = Arc::<AtomicU32>::default();
        assert!(syncpoint.register_callback(1, counting(&fired)).is_some());
        assert_eq!(syncpoint.increment(), 0xFFFF_FFFF);
        assert_eq!(syncpoint.increment(), 0);
        assert_eq!(fired.load(Ordering::SeqCst), 0);
        assert_eq!(syncpoint.increment(), 1);
        assert_eq!(fired.load(Ordering::SeqCst), 1);
    }
}
