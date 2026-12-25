// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The scheduler's priority queue. Mirrors C# `KPriorityQueue`.
//!
//! For each CPU core it keeps a "scheduled" queue (threads that may run on that
//! core) and a "suggested" queue (threads that could migrate to it), bucketed by
//! priority. A per-core 64-bit priority bitmask gives O(1) highest-priority
//! lookup (lowest priority number = highest priority = lowest set bit).
//!
//! C# uses intrusive linked lists of `KThread`; this safe-Rust port stores
//! thread ids in `VecDeque`s, which yields identical scheduling decisions.

use std::collections::VecDeque;

/// Number of thread priorities (0 = highest .. 63 = lowest).
pub const PRIORITIES_COUNT: usize = 64;

/// Identifies a thread within the scheduler (an index/handle into the thread
/// table).
pub type ThreadId = u32;

/// Per-core, per-priority scheduled and suggested thread queues.
#[derive(Debug, Clone)]
pub struct KPriorityQueue {
    scheduled: Vec<[VecDeque<ThreadId>; PRIORITIES_COUNT]>,
    suggested: Vec<[VecDeque<ThreadId>; PRIORITIES_COUNT]>,
    scheduled_prio_mask: Vec<u64>,
    suggested_prio_mask: Vec<u64>,
    scheduled_count: Vec<usize>,
}

fn empty_priorities() -> [VecDeque<ThreadId>; PRIORITIES_COUNT] {
    std::array::from_fn(|_| VecDeque::new())
}

fn remove_thread(queue: &mut VecDeque<ThreadId>, thread: ThreadId) -> bool {
    let Some(index) = queue.iter().position(|&t| t == thread) else {
        return false;
    };
    queue.remove(index);
    true
}

impl KPriorityQueue {
    /// Creates an empty priority queue for `cores` CPU cores.
    #[must_use]
    pub fn new(cores: usize) -> Self {
        Self {
            scheduled: (0..cores).map(|_| empty_priorities()).collect(),
            suggested: (0..cores).map(|_| empty_priorities()).collect(),
            scheduled_prio_mask: vec![0; cores],
            suggested_prio_mask: vec![0; cores],
            scheduled_count: vec![0; cores],
        }
    }

    /// Adds `thread` to the back of the scheduled queue for `(prio, core)`.
    pub fn schedule(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() {
            return;
        }
        let queue = &mut self.scheduled[core][prio];
        if !queue.contains(&thread) {
            queue.push_back(thread);
            self.scheduled_count[core] += 1;
        }
        self.scheduled_prio_mask[core] |= 1u64 << prio;
    }

    /// Adds `thread` to the front of the scheduled queue for `(prio, core)`.
    pub fn schedule_prepend(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() {
            return;
        }
        let queue = &mut self.scheduled[core][prio];
        if !remove_thread(queue, thread) {
            self.scheduled_count[core] += 1;
        }
        queue.push_front(thread);
        self.scheduled_prio_mask[core] |= 1u64 << prio;
    }

    /// Removes `thread` from the scheduled queue for `(prio, core)`.
    pub fn unschedule(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() {
            return;
        }
        if remove_thread(&mut self.scheduled[core][prio], thread) {
            self.scheduled_count[core] = self.scheduled_count[core].saturating_sub(1);
        }
        if self.scheduled[core][prio].is_empty() {
            self.scheduled_prio_mask[core] &= !(1u64 << prio);
        }
    }

    /// Moves `thread` to the back of its scheduled queue and returns the new
    /// front (the thread that should now run). Mirrors C# `Reschedule`.
    pub fn reschedule(&mut self, prio: usize, core: usize, thread: ThreadId) -> Option<ThreadId> {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() {
            return None;
        }
        let queue = &mut self.scheduled[core][prio];
        if remove_thread(queue, thread) {
            queue.push_back(thread);
        }
        queue.front().copied()
    }

    /// Adds `thread` to the front of the suggested queue for `(prio, core)`.
    pub fn suggest(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.suggested.len() {
            return;
        }
        let queue = &mut self.suggested[core][prio];
        remove_thread(queue, thread);
        queue.push_front(thread);
        self.suggested_prio_mask[core] |= 1u64 << prio;
    }

    /// Removes `thread` from the suggested queue for `(prio, core)`.
    pub fn unsuggest(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.suggested.len() {
            return;
        }
        remove_thread(&mut self.suggested[core][prio], thread);
        if self.suggested[core][prio].is_empty() {
            self.suggested_prio_mask[core] &= !(1u64 << prio);
        }
    }

    /// The highest-priority scheduled thread on `core`, or `None` if the core
    /// has no runnable threads.
    #[must_use]
    pub fn highest_scheduled(&self, core: usize) -> Option<ThreadId> {
        if core >= self.scheduled.len() {
            return None;
        }
        let mask = self.scheduled_prio_mask[core];
        if mask == 0 {
            return None;
        }
        let prio = mask.trailing_zeros() as usize;
        self.scheduled[core][prio].front().copied()
    }

    /// The front scheduled thread on `core` at exact priority `prio`, if any.
    #[must_use]
    pub fn highest_scheduled_at_prio(&self, core: usize, prio: usize) -> Option<ThreadId> {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() {
            return None;
        }
        self.scheduled[core][prio].front().copied()
    }

    /// The `index`-th scheduled thread on `core` in descending priority order
    /// (`0` = highest-priority front), mirroring C# `ScheduledThreadsElementAtOrDefault`.
    #[must_use]
    pub fn scheduled_element_at(&self, core: usize, index: usize) -> Option<ThreadId> {
        if core >= self.scheduled.len() {
            return None;
        }
        let mut remaining = index;
        let mut mask = self.scheduled_prio_mask[core];
        while mask != 0 {
            let prio = mask.trailing_zeros() as usize;
            mask &= !(1u64 << prio);
            let bucket = &self.scheduled[core][prio];
            if remaining < bucket.len() {
                return bucket.get(remaining).copied();
            }
            remaining -= bucket.len();
        }
        None
    }

    /// `true` if `core` has any scheduled thread.
    #[must_use]
    pub fn has_scheduled(&self, core: usize) -> bool {
        core < self.scheduled_prio_mask.len() && self.scheduled_prio_mask[core] != 0
    }

    /// Total number of scheduled runnable threads on `core` across all priorities.
    #[must_use]
    pub fn scheduled_count(&self, core: usize) -> usize {
        self.scheduled_count.get(core).copied().unwrap_or(0)
    }

    /// Number of runnable threads in `core`'s highest-priority non-empty bucket
    /// (`0` if `core` is idle). Used to detect lock-free no-op `svcSleepThread(0)`
    /// yields when no same-priority sibling exists on `core`.
    #[must_use]
    pub fn highest_scheduled_bucket_len(&self, core: usize) -> usize {
        if core >= self.scheduled.len() {
            return 0;
        }
        let mask = self.scheduled_prio_mask[core];
        if mask == 0 {
            return 0;
        }
        let prio = mask.trailing_zeros() as usize;
        self.scheduled[core][prio].len()
    }

    /// `true` if `core` has any suggested threads eligible to migrate to it.
    #[must_use]
    pub fn has_suggested(&self, core: usize) -> bool {
        core < self.suggested_prio_mask.len() && self.suggested_prio_mask[core] != 0
    }

    /// Visit suggested threads that may migrate to `core` in descending priority
    /// order without heap allocation, stopping early when `visitor` returns `false`.
    pub fn for_each_suggested(&self, core: usize, mut visitor: impl FnMut(ThreadId) -> bool) {
        if core >= self.suggested.len() {
            return;
        }
        let mut mask = self.suggested_prio_mask[core];
        while mask != 0 {
            let prio = mask.trailing_zeros() as usize;
            mask &= !(1u64 << prio);
            for &tid in &self.suggested[core][prio] {
                if !visitor(tid) {
                    return;
                }
            }
        }
    }

    /// Scheduled threads on `core` in descending priority order.
    #[must_use]
    pub fn scheduled_threads(&self, core: usize) -> Vec<ThreadId> {
        if core >= self.scheduled.len() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut mask = self.scheduled_prio_mask[core];
        while mask != 0 {
            let prio = mask.trailing_zeros() as usize;
            mask &= !(1u64 << prio);
            out.extend(self.scheduled[core][prio].iter().copied());
        }
        out
    }

    /// Suggested threads that may migrate to `core`, in descending priority order.
    #[must_use]
    pub fn suggested_threads(&self, core: usize) -> Vec<ThreadId> {
        if core >= self.suggested.len() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut mask = self.suggested_prio_mask[core];
        while mask != 0 {
            let prio = mask.trailing_zeros() as usize;
            mask &= !(1u64 << prio);
            out.extend(self.suggested[core][prio].iter().copied());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::KPriorityQueue;

    #[test]
    fn highest_priority_runs_first() {
        let mut q = KPriorityQueue::new(4);
        q.schedule(30, 0, 100);
        q.schedule(10, 0, 200); // higher priority (lower number)
        q.schedule(10, 0, 201);
        assert_eq!(q.highest_scheduled(0), Some(200));
        assert_eq!(q.scheduled_threads(0), vec![200, 201, 100]);
    }

    #[test]
    fn reschedule_rotates_within_priority() {
        let mut q = KPriorityQueue::new(4);
        q.schedule(10, 0, 1);
        q.schedule(10, 0, 2);
        q.schedule(10, 0, 3);
        // Round-robin: moving the front to the back yields the next thread.
        assert_eq!(q.reschedule(10, 0, 1), Some(2));
        assert_eq!(q.scheduled_threads(0), vec![2, 3, 1]);
    }

    #[test]
    fn unschedule_clears_priority_bit() {
        let mut q = KPriorityQueue::new(4);
        q.schedule(5, 1, 42);
        assert!(q.has_scheduled(1));
        q.unschedule(5, 1, 42);
        assert!(!q.has_scheduled(1));
        assert_eq!(q.highest_scheduled(1), None);
    }

    #[test]
    fn suggested_independent_of_scheduled() {
        let mut q = KPriorityQueue::new(4);
        q.suggest(8, 2, 7);
        // Suggestions don't make a core's scheduled set non-empty.
        assert!(!q.has_scheduled(2));
        assert!(q.has_suggested(2));
        let mut visited = Vec::new();
        q.for_each_suggested(2, |tid| {
            visited.push(tid);
            true
        });
        assert_eq!(visited, q.suggested_threads(2));
        q.unsuggest(8, 2, 7);
        assert!(!q.has_suggested(2));
    }

    #[test]
    fn cores_are_independent() {
        let mut q = KPriorityQueue::new(4);
        q.schedule(10, 0, 1);
        q.schedule(20, 3, 2);
        assert_eq!(q.highest_scheduled(0), Some(1));
        assert_eq!(q.highest_scheduled(3), Some(2));
        assert_eq!(q.highest_scheduled(1), None);
    }

    #[test]
    fn scheduled_counts_and_highest_bucket_len_stay_exact() {
        let mut q = KPriorityQueue::new(4);
        assert_eq!(q.scheduled_count(0), 0);
        assert_eq!(q.highest_scheduled_bucket_len(0), 0);
        q.schedule(20, 0, 1);
        q.schedule(30, 0, 2);
        assert_eq!(q.scheduled_count(0), 2);
        // Only one thread at the highest priority (20), even though prio 30 has a thread.
        assert_eq!(q.highest_scheduled_bucket_len(0), 1);
        q.schedule(20, 0, 3);
        assert_eq!(q.scheduled_count(0), 3);
        assert_eq!(q.highest_scheduled_bucket_len(0), 2);
        // Duplicate schedule / prepend does not double-count.
        q.schedule(20, 0, 3);
        q.schedule_prepend(20, 0, 3);
        assert_eq!(q.scheduled_count(0), 3);
        assert_eq!(q.highest_scheduled_bucket_len(0), 2);
        q.unschedule(20, 0, 1);
        assert_eq!(q.scheduled_count(0), 2);
        assert_eq!(q.highest_scheduled_bucket_len(0), 1);
        q.unschedule(20, 0, 3);
        assert_eq!(q.scheduled_count(0), 1);
        assert_eq!(q.highest_scheduled_bucket_len(0), 1);
        q.unschedule(30, 0, 2);
        assert_eq!(q.scheduled_count(0), 0);
        assert_eq!(q.highest_scheduled_bucket_len(0), 0);
    }
}
