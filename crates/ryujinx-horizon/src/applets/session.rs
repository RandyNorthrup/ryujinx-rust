// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The data pipe between a library applet and the system. Port of C#
//! `Ryujinx.HLE.HOS.Services.Am.AppletAE.AppletSession`.
//!
//! An applet and its host each hold one end of a bidirectional FIFO of byte
//! buffers (the serialized `IStorage` payloads exchanged over the normal /
//! interactive channels). Pushing on one end enqueues on the other end's input;
//! [`AppletSession::consumer`] returns the opposite end (the two share the same
//! pair of queues, swapped).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

type Fifo = Arc<Mutex<VecDeque<Vec<u8>>>>;

/// Locks `fifo`, recovering the guard if a previous holder panicked (poison).
fn lock(fifo: &Fifo) -> MutexGuard<'_, VecDeque<Vec<u8>>> {
    fifo.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One end of a bidirectional applet data pipe.
#[derive(Clone)]
pub struct AppletSession {
    input: Fifo,
    output: Fifo,
}

impl Default for AppletSession {
    fn default() -> Self {
        Self::new()
    }
}

impl AppletSession {
    /// Creates a new pipe end with empty queues.
    #[must_use]
    pub fn new() -> Self {
        Self {
            input: Fifo::default(),
            output: Fifo::default(),
        }
    }

    /// Pushes a data item onto the output queue (the other end's input).
    pub fn push(&self, data: Vec<u8>) {
        lock(&self.output).push_back(data);
    }

    /// Pops the next data item from the input queue, if any.
    #[must_use]
    pub fn pop(&self) -> Option<Vec<u8>> {
        lock(&self.input).pop_front()
    }

    /// The number of data items waiting to be popped.
    #[must_use]
    pub fn input_len(&self) -> usize {
        lock(&self.input).len()
    }

    /// Whether there is no data waiting to be popped.
    #[must_use]
    pub fn input_is_empty(&self) -> bool {
        lock(&self.input).is_empty()
    }

    /// The opposite end of this pipe: its input is this end's output and vice
    /// versa (the two ends share the same pair of queues).
    #[must_use]
    pub fn consumer(&self) -> Self {
        Self {
            input: Arc::clone(&self.output),
            output: Arc::clone(&self.input),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AppletSession;

    #[test]
    fn data_flows_from_producer_to_consumer() {
        let host = AppletSession::new();
        let applet = host.consumer();

        host.push(b"to-applet".to_vec());
        assert_eq!(applet.input_len(), 1);
        assert!(host.input_is_empty());
        assert_eq!(applet.pop().as_deref(), Some(&b"to-applet"[..]));
        assert!(applet.pop().is_none());
    }

    #[test]
    fn pipe_is_bidirectional() {
        let host = AppletSession::new();
        let applet = host.consumer();

        applet.push(b"reply".to_vec());
        assert_eq!(host.pop().as_deref(), Some(&b"reply"[..]));
    }

    #[test]
    fn preserves_fifo_order() {
        let host = AppletSession::new();
        let applet = host.consumer();
        host.push(vec![1]);
        host.push(vec![2]);
        host.push(vec![3]);
        assert_eq!(applet.pop(), Some(vec![1]));
        assert_eq!(applet.pop(), Some(vec![2]));
        assert_eq!(applet.pop(), Some(vec![3]));
    }
}
