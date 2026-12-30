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

/// Per-core, per-priority scheduled queues and global priority-bucketed
/// suggested thread queues.
#[derive(Debug, Clone)]
pub struct KPriorityQueue {
    scheduled: Vec<[VecDeque<ThreadId>; PRIORITIES_COUNT]>,
    /// Global suggested threads bucketed by priority (`0..64`), storing each
    /// thread once as `(thread_id, eligible_cores_bitmask)` instead of
    /// duplicating entries across per-core queues.
    suggested: [VecDeque<(ThreadId, u64)>; PRIORITIES_COUNT],
    scheduled_prio_mask: Vec<u64>,
    /// Bit `p` is set iff `suggested[p]` is non-empty.
    suggested_prio_mask: u64,
    /// Per-core count of entries in `suggested` with bit `core` set.
    suggested_core_count: Vec<usize>,
    scheduled_count: Vec<usize>,
}

fn empty_priorities() -> [VecDeque<ThreadId>; PRIORITIES_COUNT] {
    std::array::from_fn(|_| VecDeque::new())
}

fn empty_suggested() -> [VecDeque<(ThreadId, u64)>; PRIORITIES_COUNT] {
    std::array::from_fn(|_| VecDeque::new())
}

#[inline]
fn remove_thread(queue: &mut VecDeque<ThreadId>, thread: ThreadId) -> bool {
    if queue.front().copied() == Some(thread) {
        queue.pop_front();
        return true;
    }
    if queue.len() <= 1 {
        return false;
    }
    if queue.back().copied() == Some(thread) {
        queue.pop_back();
        return true;
    }
    if queue.len() == 2 {
        return false;
    }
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
            suggested: empty_suggested(),
            scheduled_prio_mask: vec![0; cores],
            suggested_prio_mask: 0,
            suggested_core_count: vec![0; cores],
            scheduled_count: vec![0; cores],
        }
    }

    #[inline]
    fn valid_cores_mask(&self) -> u64 {
        let cores = self.scheduled.len();
        if cores >= 64 {
            u64::MAX
        } else {
            (1u64 << cores) - 1
        }
    }

    #[inline]
    fn add_suggested_core_counts(&mut self, mut mask: u64) {
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(cnt) = self.suggested_core_count.get_mut(c) {
                *cnt += 1;
            }
        }
    }

    #[inline]
    fn sub_suggested_core_counts(&mut self, mut mask: u64) {
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(cnt) = self.suggested_core_count.get_mut(c) {
                *cnt = cnt.saturating_sub(1);
            }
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

    /// Adds `thread` to the back of the scheduled queue for `(prio, core)`
    /// without scanning for duplicates. Caller must guarantee `thread` is not
    /// currently scheduled on `(prio, core)` (e.g. waking from a blocked state).
    pub fn schedule_fresh(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() {
            return;
        }
        let queue = &mut self.scheduled[core][prio];
        debug_assert!(!queue.contains(&thread));
        queue.push_back(thread);
        self.scheduled_count[core] += 1;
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

    /// Adds `thread` to the front of the global suggested queue at `prio` for
    /// all valid cores in `core_mask`.
    pub fn suggest_mask(&mut self, prio: usize, core_mask: u64, thread: ThreadId) {
        let mask = core_mask & self.valid_cores_mask();
        if prio >= PRIORITIES_COUNT || mask == 0 {
            return;
        }
        let queue = &mut self.suggested[prio];
        let old_mask = queue
            .iter()
            .position(|&(t, _)| t == thread)
            .and_then(|idx| queue.remove(idx))
            .map_or(0, |(_, m)| m);
        let combined = old_mask | mask;
        queue.push_front((thread, combined));
        self.suggested_prio_mask |= 1u64 << prio;
        let added = combined & !old_mask;
        if added != 0 {
            self.add_suggested_core_counts(added);
        }
    }

    /// Adds `thread` to the front of the global suggested queue at `prio` for
    /// all valid cores in `core_mask` without scanning for duplicates. Caller
    /// must guarantee `thread` is not currently suggested at `prio`.
    pub fn suggest_mask_fresh(&mut self, prio: usize, core_mask: u64, thread: ThreadId) {
        let mask = core_mask & self.valid_cores_mask();
        if prio >= PRIORITIES_COUNT || mask == 0 {
            return;
        }
        let queue = &mut self.suggested[prio];
        debug_assert!(!queue.iter().any(|&(t, _)| t == thread));
        queue.push_front((thread, mask));
        self.suggested_prio_mask |= 1u64 << prio;
        self.add_suggested_core_counts(mask);
    }

    /// Removes `thread` from the global suggested queue at `prio` across all
    /// cores in a single scan, with O(1) `front()`/`back()` fast checks.
    pub fn unsuggest_all(&mut self, prio: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT {
            return;
        }
        let queue = &mut self.suggested[prio];
        let removed_mask = if queue.front().is_some_and(|&(t, _)| t == thread) {
            queue.pop_front().map_or(0, |(_, m)| m)
        } else if queue.len() <= 1 {
            return;
        } else if queue.back().is_some_and(|&(t, _)| t == thread) {
            queue.pop_back().map_or(0, |(_, m)| m)
        } else if queue.len() == 2 {
            return;
        } else {
            let Some(idx) = queue.iter().position(|&(t, _)| t == thread) else {
                return;
            };
            queue.remove(idx).map_or(0, |(_, m)| m)
        };
        if queue.is_empty() {
            self.suggested_prio_mask &= !(1u64 << prio);
        }
        self.sub_suggested_core_counts(removed_mask);
    }

    /// Atomically updates `thread`'s suggested core bitmask at `prio` by
    /// clearing `remove_mask` and setting `add_mask` in a single scan.
    pub fn update_suggested_cores(
        &mut self,
        prio: usize,
        thread: ThreadId,
        add_mask: u64,
        remove_mask: u64,
    ) {
        if prio >= PRIORITIES_COUNT {
            return;
        }
        let valid = self.valid_cores_mask();
        let add = add_mask & valid;
        let rem = remove_mask & valid;
        if add == 0 && rem == 0 {
            return;
        }
        let queue = &mut self.suggested[prio];
        if let Some(idx) = queue.iter().position(|&(t, _)| t == thread) {
            let old_mask = queue[idx].1;
            let new_mask = (old_mask & !rem) | add;
            if new_mask == 0 {
                queue.remove(idx);
                if queue.is_empty() {
                    self.suggested_prio_mask &= !(1u64 << prio);
                }
            } else if add != 0 {
                queue.remove(idx);
                queue.push_front((thread, new_mask));
            } else {
                queue[idx].1 = new_mask;
            }
            let removed_bits = old_mask & !new_mask;
            let added_bits = new_mask & !old_mask;
            if removed_bits != 0 {
                self.sub_suggested_core_counts(removed_bits);
            }
            if added_bits != 0 {
                self.add_suggested_core_counts(added_bits);
            }
        } else if add != 0 {
            queue.push_front((thread, add));
            self.suggested_prio_mask |= 1u64 << prio;
            self.add_suggested_core_counts(add);
        }
    }

    /// Adds `thread` to the front of the suggested queue for `(prio, core)`.
    pub fn suggest(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if core >= self.scheduled.len() || core >= 64 {
            return;
        }
        self.suggest_mask(prio, 1u64 << core, thread);
    }

    /// Adds `thread` to the front of the suggested queue for `(prio, core)`
    /// without expecting `(prio, core)` to already be set for `thread`.
    pub fn suggest_fresh(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if prio >= PRIORITIES_COUNT || core >= self.scheduled.len() || core >= 64 {
            return;
        }
        let bit = 1u64 << core;
        debug_assert!(
            !self.suggested[prio]
                .iter()
                .any(|&(t, m)| t == thread && (m & bit) != 0)
        );
        self.suggest_mask(prio, bit, thread);
    }

    /// Removes `thread` from the suggested queue for `(prio, core)`.
    pub fn unsuggest(&mut self, prio: usize, core: usize, thread: ThreadId) {
        if core >= self.scheduled.len() || core >= 64 {
            return;
        }
        self.update_suggested_cores(prio, thread, 0, 1u64 << core);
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
        self.suggested_core_count.get(core).copied().unwrap_or(0) != 0
    }

    /// Visit suggested threads that may migrate to `core` in descending priority
    /// order without heap allocation, stopping early when `visitor` returns `false`.
    pub fn for_each_suggested(&self, core: usize, mut visitor: impl FnMut(ThreadId) -> bool) {
        if core >= self.scheduled.len() || core >= 64 || !self.has_suggested(core) {
            return;
        }
        let core_bit = 1u64 << core;
        let mut mask = self.suggested_prio_mask;
        while mask != 0 {
            let prio = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            for &(tid, core_mask) in &self.suggested[prio] {
                if (core_mask & core_bit) != 0 && !visitor(tid) {
                    return;
                }
            }
        }
    }

    /// Visit global suggested entries `(prio, thread, core_mask)` in descending
    /// priority order up to and including `max_prio`, stopping early when
    /// `visitor` returns `false`.
    pub fn for_each_suggested_up_to_prio(
        &self,
        max_prio: usize,
        mut visitor: impl FnMut(usize, ThreadId, u64) -> bool,
    ) {
        let mut mask = self.suggested_prio_mask;
        while mask != 0 {
            let prio = mask.trailing_zeros() as usize;
            if prio > max_prio {
                return;
            }
            mask &= mask - 1;
            for &(tid, core_mask) in &self.suggested[prio] {
                if !visitor(prio, tid, core_mask) {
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
        let mut out = Vec::new();
        self.for_each_suggested(core, |tid| {
            out.push(tid);
            true
        });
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

    #[test]
    fn schedule_fresh_and_suggest_fresh_match_standard_ops() {
        let mut q = KPriorityQueue::new(4);
        q.schedule_fresh(20, 0, 10);
        q.schedule_fresh(20, 0, 11);
        q.schedule_fresh(10, 0, 12);
        assert_eq!(q.scheduled_count(0), 3);
        assert_eq!(q.highest_scheduled(0), Some(12));
        assert_eq!(q.scheduled_threads(0), vec![12, 10, 11]);

        q.suggest_fresh(20, 1, 10);
        q.suggest_fresh(10, 1, 12);
        assert!(q.has_suggested(1));
        assert_eq!(q.suggested_threads(1), vec![12, 10]);

        q.unschedule(10, 0, 12);
        q.unsuggest(10, 1, 12);
        assert_eq!(q.scheduled_count(0), 2);
        assert_eq!(q.highest_scheduled(0), Some(10));
        assert_eq!(q.suggested_threads(1), vec![10]);
    }

    #[test]
    fn global_suggested_mask_ops_stay_exact() {
        let mut q = KPriorityQueue::new(6);
        q.suggest_mask_fresh(30, 0b11_1110, 100);
        q.suggest_mask_fresh(20, 0b00_1100, 200);
        assert!(!q.has_suggested(0));
        assert!(q.has_suggested(1));
        assert!(q.has_suggested(2));
        assert_eq!(q.suggested_threads(2), vec![200, 100]);
        assert_eq!(q.suggested_threads(5), vec![100]);

        // Transfer thread 100 from core 0 -> core 2: remove bit 2, add bit 0.
        q.update_suggested_cores(30, 100, 1u64 << 0, 1u64 << 2);
        assert!(q.has_suggested(0));
        assert_eq!(q.suggested_threads(0), vec![100]);
        assert_eq!(q.suggested_threads(2), vec![200]);

        // Priority-capped global scan stops at max_prio.
        let mut seen = Vec::new();
        q.for_each_suggested_up_to_prio(25, |prio, tid, mask| {
            seen.push((prio, tid, mask));
            true
        });
        assert_eq!(seen, vec![(20, 200, 0b00_1100)]);

        // Single-scan removal clears all cores for thread 100.
        q.unsuggest_all(30, 100);
        assert!(!q.has_suggested(0));
        assert!(!q.has_suggested(1));
        assert!(q.has_suggested(2));
        assert!(!q.has_suggested(5));

        q.unsuggest_all(20, 200);
        for c in 0..6 {
            assert!(!q.has_suggested(c));
        }
    }

    #[test]
    fn unschedule_and_unsuggest_all_handle_front_back_middle_and_missing() {
        let mut q = KPriorityQueue::new(4);
        // Empty and single-element missing checks.
        q.unschedule(10, 0, 99);
        q.unsuggest_all(10, 99);

        q.schedule(10, 0, 1);
        q.unschedule(10, 0, 99);
        assert_eq!(q.scheduled_threads(0), vec![1]);

        q.schedule(10, 0, 2);
        q.schedule(10, 0, 3);
        q.schedule(10, 0, 4);
        // Front O(1) removal.
        q.unschedule(10, 0, 1);
        assert_eq!(q.scheduled_threads(0), vec![2, 3, 4]);
        // Back O(1) removal.
        q.unschedule(10, 0, 4);
        assert_eq!(q.scheduled_threads(0), vec![2, 3]);
        // Re-add and test middle removal.
        q.schedule(10, 0, 5);
        q.unschedule(10, 0, 3);
        assert_eq!(q.scheduled_threads(0), vec![2, 5]);
        // Missing in 2-element queue.
        q.unschedule(10, 0, 99);
        assert_eq!(q.scheduled_threads(0), vec![2, 5]);

        // Suggested queue front/back/middle/missing removals.
        q.suggest_mask_fresh(15, 0b0010, 10);
        q.suggest_mask_fresh(15, 0b0100, 20);
        q.suggest_mask_fresh(15, 0b1000, 30);
        q.suggest_mask_fresh(15, 0b0001, 40);
        // Order in `suggested[15]` is [40, 30, 20, 10].
        q.unsuggest_all(15, 40); // front
        assert!(!q.has_suggested(0));
        q.unsuggest_all(15, 10); // back
        assert!(!q.has_suggested(1));
        q.suggest_mask_fresh(15, 0b0001, 50); // [50, 30, 20]
        q.unsuggest_all(15, 30); // middle
        assert!(!q.has_suggested(3));
        assert!(q.has_suggested(0));
        assert!(q.has_suggested(2));
        q.unsuggest_all(15, 99); // missing in 2-element queue
        assert!(q.has_suggested(0));
        assert!(q.has_suggested(2));
    }
}
