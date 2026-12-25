// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Lock-free delivery of a completed wait's result to the woken host thread.
//!
//! The waker holds the kernel lock and already knows how the wait ended, so it
//! publishes the outcome here before the thread is rescheduled. The woken thread
//! then finalizes its SVC result registers without contending on the kernel lock
//! a second time.

use std::sync::atomic::{AtomicU64, Ordering};

/// Set in `WaitResultSlot::completion` while an unread result is stored.
const COMPLETED: u64 = 1 << 63;
/// Bit position of the signaled handle index (`0..64`).
const INDEX_SHIFT: u32 = 32;

/// Which wait a blocked thread is parked in, selecting the result its waker
/// publishes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum WaitKind {
    /// A block whose SVC result needs no finalizing on wake (sleep, mutex
    /// arbitration, off-core IPC wait).
    #[default]
    Plain,
    /// `svcWaitProcessWideKeyAtomic`.
    CondVar,
    /// `svcWaitForAddress`.
    Arbiter,
    /// `svcWaitSynchronization`.
    Sync,
}

/// One thread's wait-result mailbox, written under the kernel lock and read
/// lock-free by the owning host thread and by the timer worker.
///
/// Attach it with
/// [`KernelContext::attach_wait_result_slot`](crate::kernel::KernelContext::attach_wait_result_slot).
#[derive(Debug, Default)]
pub struct WaitResultSlot {
    /// `COMPLETED | index << INDEX_SHIFT | result code`, or `0` when empty.
    completion: AtomicU64,
    /// Mirror of `KThread::wait_generation`.
    generation: AtomicU64,
}

impl WaitResultSlot {
    /// Creates an empty slot.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            completion: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        }
    }

    /// Records that the thread entered the wait tagged `generation`, discarding
    /// any unread result.
    pub(crate) fn begin(&self, generation: u64) {
        self.completion.store(0, Ordering::Relaxed);
        self.generation.store(generation, Ordering::Release);
    }

    /// Records that the wait ended (advancing to `generation`), storing its
    /// `(result code, signaled index)` when the SVC reports one.
    pub(crate) fn finish(&self, generation: u64, completion: Option<(u32, u64)>) {
        if let Some((result, index)) = completion {
            self.completion.store(
                COMPLETED | (index << INDEX_SHIFT) | u64::from(result),
                Ordering::Release,
            );
        }
        self.generation.store(generation, Ordering::Release);
    }

    /// Takes the `(result code, signaled index)` the last wake published, or
    /// `None` when it published none.
    #[must_use]
    pub fn take(&self) -> Option<(u32, u64)> {
        let packed = self.completion.swap(0, Ordering::AcqRel);
        (packed & COMPLETED != 0).then(|| {
            let result = u32::try_from(packed & u64::from(u32::MAX)).unwrap_or(u32::MAX);
            (result, (packed & !COMPLETED) >> INDEX_SHIFT)
        })
    }

    /// The thread's current wait generation. Generations only grow, so a value
    /// other than the one a timer was tagged with proves that wait already ended.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::WaitResultSlot;

    #[test]
    fn round_trips_result_and_index_exactly_once() {
        let slot = WaitResultSlot::new();
        assert_eq!(slot.take(), None);

        slot.begin(5);
        assert_eq!((slot.generation(), slot.take()), (5, None));

        slot.finish(6, Some((0xEA01, 63)));
        assert_eq!(slot.generation(), 6);
        assert_eq!(slot.take(), Some((0xEA01, 63)));
        assert_eq!(slot.take(), None, "a result is consumed by its reader");

        slot.begin(7);
        slot.finish(8, Some((u32::MAX, 0)));
        assert_eq!(slot.take(), Some((u32::MAX, 0)));
    }

    #[test]
    fn a_new_wait_discards_an_unread_result() {
        let slot = WaitResultSlot::new();
        slot.finish(1, Some((0, 3)));
        slot.begin(2);
        slot.finish(3, None);
        assert_eq!(slot.take(), None);
    }
}
