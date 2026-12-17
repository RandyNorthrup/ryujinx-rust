// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The cooperative core of the kernel scheduler.
//!
//! A focused port of C# `KScheduler`: it tracks the running thread per core and
//! selects the highest-priority runnable thread, with round-robin rotation
//! within a priority. Sits on top of [`KPriorityQueue`].
//!
//! The full C# scheduler also does core migration, affinity rebalancing, and
//! preemption timers; those layer onto this core selection logic and are added
//! alongside CPU integration (Phase 6).

use super::priority_queue::{KPriorityQueue, ThreadId};

/// Selects which thread runs on each CPU core.
#[derive(Debug, Clone)]
pub struct KScheduler {
    queue: KPriorityQueue,
    current: Vec<Option<ThreadId>>,
    cores: usize,
}

impl KScheduler {
    /// Creates a scheduler for `cores` CPU cores.
    #[must_use]
    pub fn new(cores: usize) -> Self {
        Self {
            queue: KPriorityQueue::new(cores),
            current: vec![None; cores],
            cores,
        }
    }

    /// Number of CPU cores.
    #[must_use]
    pub const fn cores(&self) -> usize {
        self.cores
    }

    /// The thread currently selected to run on `core`.
    #[must_use]
    pub fn current(&self, core: usize) -> Option<ThreadId> {
        self.current.get(core).copied().flatten()
    }

    /// Makes `thread` runnable on `core` at `priority` (adds it to the ready
    /// queue).
    pub fn make_runnable(&mut self, thread: ThreadId, priority: usize, core: usize) {
        self.queue.schedule(priority, core, thread);
    }

    /// Removes `thread` from the ready queue of `core` (e.g. on block/exit).
    pub fn make_unrunnable(&mut self, thread: ThreadId, priority: usize, core: usize) {
        self.queue.unschedule(priority, core, thread);
        if self.current(core) == Some(thread) {
            self.current[core] = None;
        }
    }

    /// Selects the highest-priority runnable thread for `core` as the current
    /// thread, returning it (or `None` if the core is idle).
    pub fn select(&mut self, core: usize) -> Option<ThreadId> {
        let next = self.queue.highest_scheduled(core);
        if let Some(slot) = self.current.get_mut(core) {
            *slot = next;
        }
        next
    }

    /// Explicitly records `thread` as the current thread on `core`.
    pub fn set_current(&mut self, core: usize, thread: Option<ThreadId>) {
        if let Some(slot) = self.current.get_mut(core) {
            *slot = thread;
        }
    }

    /// Yields the current thread on `core` (priority `priority`): rotates it to
    /// the back of its priority queue and selects the next thread to run.
    pub fn yield_current(&mut self, core: usize, priority: usize) -> Option<ThreadId> {
        if let Some(thread) = self.current(core) {
            self.queue.reschedule(priority, core, thread);
        }
        self.select(core)
    }

    /// Access to the underlying priority queue (for migration/suggestion ops).
    #[must_use]
    pub const fn queue(&self) -> &KPriorityQueue {
        &self.queue
    }

    /// Mutable access to the underlying priority queue.
    pub const fn queue_mut(&mut self) -> &mut KPriorityQueue {
        &mut self.queue
    }
}

#[cfg(test)]
mod tests {
    use super::KScheduler;

    #[test]
    fn selects_highest_priority() {
        let mut sched = KScheduler::new(4);
        sched.make_runnable(100, 30, 0);
        sched.make_runnable(200, 10, 0); // higher priority
        assert_eq!(sched.select(0), Some(200));
        assert_eq!(sched.current(0), Some(200));
    }

    #[test]
    fn round_robin_within_priority_on_yield() {
        let mut sched = KScheduler::new(4);
        sched.make_runnable(1, 20, 0);
        sched.make_runnable(2, 20, 0);
        sched.make_runnable(3, 20, 0);
        assert_eq!(sched.select(0), Some(1));
        // Yielding rotates to the next same-priority thread.
        assert_eq!(sched.yield_current(0, 20), Some(2));
        assert_eq!(sched.yield_current(0, 20), Some(3));
        assert_eq!(sched.yield_current(0, 20), Some(1));
    }

    #[test]
    fn unrunnable_thread_is_descheduled() {
        let mut sched = KScheduler::new(4);
        sched.make_runnable(1, 20, 0);
        sched.make_runnable(2, 25, 0);
        assert_eq!(sched.select(0), Some(1));
        sched.make_unrunnable(1, 20, 0);
        assert_eq!(sched.select(0), Some(2));
    }

    #[test]
    fn idle_core_selects_none() {
        let mut sched = KScheduler::new(4);
        assert_eq!(sched.select(2), None);
        assert_eq!(sched.current(2), None);
    }
}
