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
        }
    }

    /// Adds `thread` to the back of the scheduled queue for `(prio, core)`.
    pub fn schedule(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() {
            return;
        }
        self.scheduled[core][prio].push_back(thread);
        self.scheduled_prio_mask[core] |= 1u64 << prio;
    }

    /// Adds `thread` to the front of the scheduled queue for `(prio, core)`.
    pub fn schedule_prepend(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() {
            return;
        }
        self.scheduled[core][prio].push_front(thread);
        self.scheduled_prio_mask[core] |= 1u64 << prio;
    }

    /// Removes `thread` from the scheduled queue for `(prio, core)`.
    pub fn unschedule(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() {
            return;
        }
        remove_thread(&mut self.scheduled[core][prio], thread);
        if self.scheduled[core][prio].is_empty() {
            self.scheduled_prio_mask[core] &= !(1u64 << prio);
        }
    }

    /// Moves `thread` to the back of its scheduled queue and returns the new
    /// front (the thread that should now run). Mirrors C# `Reschedule`.
    pub fn reschedule(&mut self, prio: usize, core: usize, thread: ThreadId) -> Option<ThreadId> {
        if prio >= PRIORITIES_COUNT {
            return None;
        }
        let queue = &mut self.scheduled[core][prio];
        remove_thread(queue, thread);
        queue.push_back(thread);
        queue.front().copied()
    }

    /// Adds `thread` to the front of the suggested queue for `(prio, core)`.
    pub fn suggest(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT {
            return;
        }
        self.suggested[core][prio].push_front(thread);
        self.suggested_prio_mask[core] |= 1u64 << prio;
    }

    /// Removes `thread` from the suggested queue for `(prio, core)`.
    pub fn unsuggest(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT {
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
        let mask = self.scheduled_prio_mask[core];
        if mask == 0 {
            return None;
        }
        let prio = mask.trailing_zeros() as usize;
        self.scheduled[core][prio].front().copied()
    }

    /// `true` if `core` has any scheduled thread.
    #[must_use]
    pub fn has_scheduled(&self, core: usize) -> bool {
        self.scheduled_prio_mask[core] != 0
    }

    /// Scheduled threads on `core` in descending priority order.
    #[must_use]
    pub fn scheduled_threads(&self, core: usize) -> Vec<ThreadId> {
        let mut out = Vec::new();
        let mut mask = self.scheduled_prio_mask[core];
        while mask != 0 {
            let prio = mask.trailing_zeros() as usize;
            mask &= !(1u64 << prio);
            out.extend(self.scheduled[core][prio].iter().copied());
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
        q.unsuggest(8, 2, 7);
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
}
