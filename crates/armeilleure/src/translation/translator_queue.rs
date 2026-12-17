// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Thread-safe re-jit request queue.
//!
//! Uses a stack (LIFO) internally -- the most recently enqueued request is
//! dequeued first, matching the C# `TranslatorQueue` behaviour. Duplicate
//! addresses are rejected.
//!
//! Waiting threads are woken via [`Condvar`] when new requests arrive or
//! when the queue is shut down.

use std::collections::HashSet;
use std::sync::{Condvar, Mutex};

use crate::state::ExecutionMode;
use crate::translation::guest_function::RejitRequest;

/// A thread-safe queue of [`RejitRequest`]s for background re-compilation.
pub struct TranslatorQueue {
    inner: Mutex<QueueInner>,
    condvar: Condvar,
}

struct QueueInner {
    requests: Vec<RejitRequest>,
    addresses: HashSet<u64>,
    disposed: bool,
}

impl TranslatorQueue {
    /// Create a new, empty translator queue.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(QueueInner {
                requests: Vec::new(),
                addresses: HashSet::new(),
                disposed: false,
            }),
            condvar: Condvar::new(),
        }
    }

    /// Number of pending requests.
    #[must_use]
    pub fn count(&self) -> usize {
        self.inner.lock().expect("poisoned lock").requests.len()
    }

    /// Enqueue a re-jit request. Duplicate addresses are silently ignored.
    pub fn enqueue(&self, address: u64, mode: ExecutionMode) {
        let mut inner = self.inner.lock().expect("poisoned lock");
        if inner.addresses.insert(address) {
            inner.requests.push(RejitRequest::new(address, mode));
            self.condvar.notify_one();
        }
    }

    /// Try to dequeue a request, blocking until one is available or the
    /// queue is disposed.
    ///
    /// Returns `Some(request)` on success, `None` if the queue was disposed.
    pub fn try_dequeue(&self) -> Option<RejitRequest> {
        let mut inner = self.inner.lock().expect("poisoned lock");
        loop {
            if let Some(req) = inner.requests.pop() {
                inner.addresses.remove(&req.address);
                return Some(req);
            }
            if inner.disposed {
                return None;
            }
            inner = self.condvar.wait(inner).expect("poisoned lock");
        }
    }

    /// Remove all pending requests.
    pub fn clear(&self) {
        let mut inner = self.inner.lock().expect("poisoned lock");
        inner.requests.clear();
        inner.addresses.clear();
        self.condvar.notify_all();
    }

    /// Shut down the queue. All waiting [`try_dequeue`](Self::try_dequeue)
    /// calls will return `None`.
    pub fn dispose(&self) {
        let mut inner = self.inner.lock().expect("poisoned lock");
        inner.disposed = true;
        inner.requests.clear();
        inner.addresses.clear();
        self.condvar.notify_all();
    }
}

impl Default for TranslatorQueue {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn enqueue_dequeue_lifo() {
        let queue = TranslatorQueue::new();
        queue.enqueue(0x1000, ExecutionMode::Aarch64);
        queue.enqueue(0x2000, ExecutionMode::Aarch64);

        // LIFO: 0x2000 comes out first.
        let req = queue.try_dequeue().unwrap();
        assert_eq!(req.address, 0x2000);
    }

    #[test]
    fn rejects_duplicate_address() {
        let queue = TranslatorQueue::new();
        queue.enqueue(0x1000, ExecutionMode::Aarch64);
        queue.enqueue(0x1000, ExecutionMode::Aarch64);
        assert_eq!(queue.count(), 1);
    }

    #[test]
    fn dispose_unblocks_waiters() {
        let queue = Arc::new(TranslatorQueue::new());
        let q2 = Arc::clone(&queue);

        let handle = thread::spawn(move || q2.try_dequeue());

        // Give the thread time to block.
        thread::sleep(std::time::Duration::from_millis(50));
        queue.dispose();

        let result = handle.join().unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn producer_consumer() {
        let queue = Arc::new(TranslatorQueue::new());
        let q2 = Arc::clone(&queue);

        let handle = thread::spawn(move || {
            let req = q2.try_dequeue();
            req.map(|r| r.address)
        });

        // Slight delay, then enqueue.
        thread::sleep(std::time::Duration::from_millis(20));
        queue.enqueue(0xABCD, ExecutionMode::Aarch64);

        let addr = handle.join().unwrap();
        assert_eq!(addr, Some(0xABCD));
    }
}
