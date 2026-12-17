// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Background work queue.
//!
//! Corresponds to C# `Ryujinx.Common.AsyncWorkQueue`.

use crossbeam::channel::{self, Receiver, Sender};
use std::thread;

/// A single-consumer background work queue.
///
/// Work items of type `T` are submitted and processed by a dedicated
/// background thread via the provided callback.
pub struct AsyncWorkQueue<T: Send + 'static> {
    sender: Sender<T>,
    handle: Option<thread::JoinHandle<()>>,
}

impl<T: Send + 'static> AsyncWorkQueue<T> {
    /// Create a new work queue.
    ///
    /// `callback` is invoked for each item on a background thread.
    /// `name` (if provided) is used as the thread name.
    ///
    /// # Panics
    ///
    /// Panics if the background thread cannot be spawned.
    pub fn new<F>(callback: F, name: Option<&str>) -> Self
    where
        F: Fn(T) + Send + 'static,
    {
        let (sender, receiver): (Sender<T>, Receiver<T>) = channel::unbounded();

        let mut builder = thread::Builder::new();
        if let Some(n) = name {
            builder = builder.name(n.to_owned());
        }

        let handle = builder
            .spawn(move || {
                for item in receiver {
                    callback(item);
                }
            })
            .expect("failed to spawn async work queue thread");

        Self {
            sender,
            handle: Some(handle),
        }
    }

    /// Submit a work item.
    ///
    /// # Errors
    ///
    /// Returns an error if the queue has been shut down.
    pub fn add(&self, item: T) -> Result<(), crossbeam::channel::SendError<T>> {
        self.sender.send(item)
    }

    /// Try to submit a work item without blocking.
    ///
    /// # Errors
    ///
    /// Returns an error if the queue has been shut down.
    pub fn try_add(&self, item: T) -> Result<(), crossbeam::channel::TrySendError<T>> {
        self.sender.try_send(item)
    }
}

impl<T: Send + 'static> Drop for AsyncWorkQueue<T> {
    fn drop(&mut self) {
        // Dropping the sender closes the channel, which ends the worker loop.
        drop(std::mem::replace(&mut self.sender, channel::unbounded().0));
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn processes_items() {
        let sum = Arc::new(AtomicUsize::new(0));
        let s = Arc::clone(&sum);

        let queue = AsyncWorkQueue::new(
            move |n: usize| {
                s.fetch_add(n, Ordering::Relaxed);
            },
            Some("test-queue"),
        );

        for i in 1..=10 {
            queue.add(i).unwrap();
        }

        drop(queue); // waits for thread to finish
        assert_eq!(sum.load(Ordering::Relaxed), 55);
    }

    #[test]
    fn graceful_shutdown() {
        let queue = AsyncWorkQueue::new(|_: u32| {}, None);
        queue.add(1).unwrap();
        drop(queue);
        // Should not hang or panic.
    }
}
