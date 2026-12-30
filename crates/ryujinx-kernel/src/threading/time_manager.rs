// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Future-invocation timer. A focused port of C#
//! `Ryujinx.HLE.HOS.Kernel.Common.KTimeManager`.
//!
//! A dedicated host thread sleeps until the nearest scheduled deadline, then
//! fires a `TimeUp` callback for the thread whose timeout elapsed. It is what
//! wakes a thread blocked with a *finite* timeout (e.g. the `timeout > 0` path of
//! `svcWaitProcessWideKeyAtomic`) when no signal arrives first -- the thread wakes
//! with a `TimedOut` result instead of waiting forever.
//!
//! The original keys waiters on an `IKFutureSchedulerObject` and calls
//! `obj.TimeUp()`; here a waiter is a [`ThreadId`] and the callback is supplied at
//! construction (so the CPU runtime can mark the thread runnable and unpark its
//! host thread). The original's host-tick math is replaced by [`std::time::Instant`] /
//! [`Duration`]; the guest passes nanosecond timeouts.
//!
//! Deadlines live in a min-heap and are canceled lazily: replacing or
//! unscheduling a thread's timer only drops its liveness record, and the worker
//! discards the stale heap entry when it surfaces. A caller that can recognize a
//! stale firing by its wait generation need not unschedule at all.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use ryujinx_common::performance_counter::PerformanceCounter;
use ryujinx_common::system_interop::HighResSleepTimer;

use super::ThreadId;
use super::fast_collections::FastIntMap;

/// Maximum per-wait condvar timeout so huge guest deadlines never overflow OS
/// wait primitives while still waking promptly when new timers are scheduled.
const MAX_WAIT_SLICE_NS: u64 = 1_000_000_000;

/// Windows condvar timeouts quantize to the 1 ms system tick, so the last
/// stretch of a wait is slept on a high-resolution timer instead.
const FINE_WAIT_NS: u64 = if cfg!(windows) { 2_000_000 } else { 0 };
/// How much earlier than the deadline the preceding condvar wait ends.
const COARSE_WAIT_MARGIN_NS: u64 = FINE_WAIT_NS / 2;
/// Bounds of one high-resolution sleep. That sleep cannot be interrupted, so
/// this also bounds how late the worker notices an earlier deadline or a stop.
const FINE_SLICE_NS: std::ops::RangeInclusive<u64> = 50_000..=500_000;

/// Heap length below which stale entries are never compacted.
const COMPACT_MIN_LEN: usize = 64;

/// A scheduled wake: fire for `thread` (at `generation`) once
/// [`PerformanceCounter::guest_elapsed_nanoseconds`] reaches `deadline_guest_ns`.
/// Mirrors the original's private `WaitingObject`.
///
/// Ordered by deadline, then by scheduling order (`sequence` is unique).
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct WaitingObject {
    deadline_guest_ns: u64,
    sequence: u64,
    thread: ThreadId,
    generation: u64,
}

struct TimerState {
    /// Every scheduled wake, nearest deadline first, stale ones included.
    waiters: BinaryHeap<Reverse<WaitingObject>>,
    /// Each thread's live wake, by `sequence`; an entry not named here is stale.
    live: FastIntMap<ThreadId, u64>,
    next_sequence: u64,
    /// Earliest guest-virtual deadline the worker is currently sleeping until
    /// (`u64::MAX` when idle, `0` when actively running/recomputing).
    worker_sleeping_until_ns: u64,
    keep_running: bool,
}

impl TimerState {
    fn new() -> Self {
        Self {
            waiters: BinaryHeap::new(),
            live: FastIntMap::default(),
            next_sequence: 0,
            worker_sleeping_until_ns: u64::MAX,
            keep_running: true,
        }
    }

    /// Adds a wake, superseding any the thread already had.
    fn schedule(&mut self, thread: ThreadId, generation: u64, deadline_guest_ns: u64) {
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        self.live.insert(thread, sequence);
        self.waiters.push(Reverse(WaitingObject {
            deadline_guest_ns,
            sequence,
            thread,
            generation,
        }));
        // Long timeouts that are repeatedly superseded would otherwise pile up
        // until their deadlines; dropping them once they outnumber the live
        // entries keeps the cost amortized O(1).
        if self.waiters.len() > COMPACT_MIN_LEN.max(self.live.len() * 4) {
            let live = &self.live;
            self.waiters
                .retain(|Reverse(w)| live.get(&w.thread) == Some(&w.sequence));
        }
    }

    /// Discards superseded or externally-stale entries off the top and returns
    /// the nearest live deadline (mirrors `GetNextWaitingObject`).
    fn next_deadline_filtering(
        &mut self,
        mut is_stale: impl FnMut(ThreadId, u64) -> bool,
    ) -> Option<u64> {
        while let Some(Reverse(next)) = self.waiters.peek() {
            if self.live.get(&next.thread) == Some(&next.sequence) {
                if !is_stale(next.thread, next.generation) {
                    return Some(next.deadline_guest_ns);
                }
                let thread = next.thread;
                self.live.remove(&thread);
            }
            self.waiters.pop();
        }
        None
    }

    /// Discards superseded entries off the top and returns the nearest live
    /// deadline (mirrors `GetNextWaitingObject`).
    #[cfg(test)]
    fn next_deadline(&mut self) -> Option<u64> {
        self.next_deadline_filtering(|_, _| false)
    }

    /// Removes the wake [`Self::next_deadline_filtering`] just reported.
    fn pop_next(&mut self) -> Option<WaitingObject> {
        let Reverse(next) = self.waiters.pop()?;
        self.live.remove(&next.thread);
        Some(next)
    }
}

struct Shared {
    state: Mutex<TimerState>,
    cvar: Condvar,
}

/// Schedules future wake-ups for timed-out threads on a dedicated host thread.
///
/// Drop stops the worker and joins it.
pub struct KTimeManager {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

impl KTimeManager {
    /// Creates a time manager whose worker calls `on_time_up(tid)` once `tid`'s
    /// scheduled deadline elapses (mirrors `IKFutureSchedulerObject.TimeUp`). The
    /// callback runs on the worker thread, with no internal lock held, so it may
    /// take other locks (e.g. the kernel) freely.
    ///
    /// # Panics
    ///
    /// Panics if the worker thread cannot be spawned.
    #[must_use]
    pub fn new(on_time_up: impl Fn(ThreadId) + Send + 'static) -> Self {
        Self::new_with_generation(move |tid, _| on_time_up(tid))
    }

    /// Creates a time manager whose worker calls `on_time_up(tid, generation)`
    /// once `tid`'s scheduled deadline elapses. Carrying the wait generation
    /// lets the kernel discard stale firings that raced with an early wake and
    /// a subsequent wait on the same thread.
    ///
    /// # Panics
    ///
    /// Panics if the worker thread cannot be spawned.
    #[must_use]
    pub fn new_with_generation(on_time_up: impl Fn(ThreadId, u64) + Send + 'static) -> Self {
        Self::new_with_stale_filter(|_, _| false, on_time_up)
    }

    /// Creates a time manager whose worker skips any heap entry for which
    /// lock-free `is_stale(tid, generation)` returns `true` (discarding it
    /// before sleeping or invoking `on_time_up`), and calls
    /// `on_time_up(tid, generation)` once a live entry's deadline elapses.
    ///
    /// `is_stale` runs while the internal timer mutex is held and must be
    /// lock-free and monotonic (once `true` for a given `(tid, generation)`,
    /// that wait can never become live again).
    ///
    /// # Panics
    ///
    /// Panics if the worker thread cannot be spawned.
    #[must_use]
    pub fn new_with_stale_filter(
        is_stale: impl Fn(ThreadId, u64) -> bool + Send + 'static,
        on_time_up: impl Fn(ThreadId, u64) + Send + 'static,
    ) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(TimerState::new()),
            cvar: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("HLE.TimeManager".into())
            .spawn(move || run(&worker_shared, is_stale, on_time_up))
            .expect("spawn time manager worker");
        Self {
            shared,
            worker: Some(worker),
        }
    }

    /// Schedule `tid` to be woken `timeout` from now (mirrors
    /// `ScheduleFutureInvocation`). Absurdly large timeouts saturate rather than
    /// overflow [`std::time::Instant`].
    ///
    /// # Panics
    ///
    /// Panics if the timer state lock is poisoned (a worker-thread panic).
    pub fn schedule_future_invocation(&self, tid: ThreadId, timeout: Duration) {
        self.schedule_future_invocation_gen(tid, 0, timeout);
    }

    /// Schedule `tid` (for a specific kernel `generation`) to be woken `timeout`
    /// from now, replacing any stale pending timer for the same thread.
    ///
    /// # Panics
    ///
    /// Panics if the timer state lock is poisoned (a worker-thread panic).
    pub fn schedule_future_invocation_gen(
        &self,
        tid: ThreadId,
        generation: u64,
        timeout: Duration,
    ) {
        let guest_now = PerformanceCounter::guest_elapsed_nanoseconds();
        let timeout_ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        let deadline_guest_ns = guest_now.saturating_add(timeout_ns);
        let should_notify = {
            let mut state = self.shared.state.lock();
            state.schedule(tid, generation, deadline_guest_ns);
            deadline_guest_ns < state.worker_sleeping_until_ns
        };
        // Only wake the worker when the new timer beats the deadline it is
        // currently sleeping until (eliminating redundant OS futex/cvar wakes).
        if should_notify {
            self.shared.cvar.notify_one();
        }
    }

    /// Cancel any pending wake for `tid` (mirrors `UnscheduleFutureInvocation`).
    /// Called once a thread is woken by a signal so its timer does not also fire.
    pub fn unschedule_future_invocation(&self, tid: ThreadId) {
        // No notify needed: removing a waiter only ever lengthens the next sleep,
        // which the worker re-evaluates when it next wakes.
        self.shared.state.lock().live.remove(&tid);
    }
}

/// The worker loop: sleep until the nearest guest-virtual deadline, then fire
/// its callback (mirrors `WaitAndCheckScheduledObjects`).
///
/// Because [`PerformanceCounter::guest_elapsed_nanoseconds`] never advances
/// faster than 1:1 wall time (and pauses during foreground Tier-0 JIT
/// compilation), sleeping for `deadline_guest_ns - guest_now` never wakes early
/// and automatically defers timers across cold-boot JIT bursts without polling.
fn run(
    shared: &Arc<Shared>,
    is_stale: impl Fn(ThreadId, u64) -> bool,
    on_time_up: impl Fn(ThreadId, u64),
) {
    let fine_timer = HighResSleepTimer::new();
    let mut state = shared.state.lock();
    loop {
        if !state.keep_running {
            return;
        }
        match state.next_deadline_filtering(&is_stale) {
            None => {
                // Nothing scheduled: sleep until a schedule (or stop) notifies us.
                state.worker_sleeping_until_ns = u64::MAX;
                shared.cvar.wait(&mut state);
                state.worker_sleeping_until_ns = 0;
            }
            Some(deadline_guest_ns) => {
                let remaining_ns = deadline_guest_ns
                    .saturating_sub(PerformanceCounter::guest_elapsed_nanoseconds());
                if remaining_ns > FINE_WAIT_NS {
                    let wait_ns = (remaining_ns - COARSE_WAIT_MARGIN_NS).min(MAX_WAIT_SLICE_NS);
                    state.worker_sleeping_until_ns = deadline_guest_ns;
                    let _ = shared
                        .cvar
                        .wait_for(&mut state, Duration::from_nanos(wait_ns));
                    state.worker_sleeping_until_ns = 0;
                } else if remaining_ns > 0 {
                    // The lock is dropped and the heap re-read afterward, so a
                    // timer scheduled meanwhile is picked up without a notify.
                    drop(state);
                    fine_timer.sleep(Duration::from_nanos(
                        remaining_ns.clamp(*FINE_SLICE_NS.start(), *FINE_SLICE_NS.end()),
                    ));
                    state = shared.state.lock();
                } else if let Some(waiter) = state.pop_next() {
                    // Fire with the lock released: the callback may take the kernel
                    // lock / unpark, and must not contend the timer's own state.
                    drop(state);
                    on_time_up(waiter.thread, waiter.generation);
                    state = shared.state.lock();
                }
            }
        }
    }
}

impl Drop for KTimeManager {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock();
            state.keep_running = false;
        }
        self.shared.cvar.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{COMPACT_MIN_LEN, KTimeManager, TimerState};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    /// Collects the thread ids the time manager fires, in order.
    fn collector() -> (Arc<Mutex<Vec<u32>>>, impl Fn(u32) + Send + 'static) {
        let fired = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&fired);
        (fired, move |tid| sink.lock().expect("fired").push(tid))
    }

    #[test]
    fn fires_after_the_deadline() {
        let (fired, on_time_up) = collector();
        let tm = KTimeManager::new(on_time_up);
        tm.schedule_future_invocation(7, Duration::from_millis(40));

        assert!(
            fired.lock().unwrap().is_empty(),
            "not fired before the deadline"
        );
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(
            *fired.lock().unwrap(),
            vec![7],
            "fired once after the deadline"
        );
    }

    #[test]
    fn unschedule_cancels_before_firing() {
        let (fired, on_time_up) = collector();
        let tm = KTimeManager::new(on_time_up);
        tm.schedule_future_invocation(9, Duration::from_millis(150));
        std::thread::sleep(Duration::from_millis(20));
        tm.unschedule_future_invocation(9);

        std::thread::sleep(Duration::from_millis(250));
        assert!(
            fired.lock().unwrap().is_empty(),
            "cancelled timer never fires"
        );
    }

    #[test]
    fn nearest_deadline_fires_first() {
        let (fired, on_time_up) = collector();
        let tm = KTimeManager::new(on_time_up);
        tm.schedule_future_invocation(1, Duration::from_millis(180));
        tm.schedule_future_invocation(2, Duration::from_millis(40));

        std::thread::sleep(Duration::from_millis(320));
        assert_eq!(
            *fired.lock().unwrap(),
            vec![2, 1],
            "nearer deadline (2) fires before 1"
        );
    }

    #[test]
    fn rescheduling_supersedes_and_stale_entries_stay_bounded() {
        let mut state = TimerState::new();
        state.schedule(1, 10, 500);
        state.schedule(2, 20, 300);
        // Thread 2 moves behind thread 1; its first entry must not resurface.
        state.schedule(2, 21, 900);
        assert_eq!(state.next_deadline(), Some(500));
        let first = state.pop_next().expect("thread 1");
        assert_eq!((first.thread, first.generation), (1, 10));
        assert_eq!(state.next_deadline(), Some(900));
        let second = state.pop_next().expect("thread 2");
        assert_eq!((second.thread, second.generation), (2, 21));
        assert_eq!(state.next_deadline(), None);

        for i in 0..10_000u64 {
            state.schedule(3, i, 1_000_000 + i);
            assert!(state.waiters.len() <= COMPACT_MIN_LEN + 1);
        }
        assert_eq!(state.next_deadline(), Some(1_009_999));
        state.live.remove(&3);
        assert_eq!(state.next_deadline(), None);
        assert!(state.waiters.is_empty());
    }

    /// An earlier timer scheduled while the worker sleeps toward a later one
    /// must fire on its own deadline, not the later one's.
    #[test]
    fn earlier_timer_preempts_a_sleeping_worker() {
        let (fired, on_time_up) = collector();
        let tm = KTimeManager::new(on_time_up);
        tm.schedule_future_invocation(1, Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(20));
        tm.schedule_future_invocation(2, Duration::from_millis(5));

        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(*fired.lock().unwrap(), vec![2]);
    }

    #[test]
    fn drop_stops_the_worker_without_firing_pending() {
        let (fired, on_time_up) = collector();
        let tm = KTimeManager::new(on_time_up);
        tm.schedule_future_invocation(3, Duration::from_millis(500));
        drop(tm); // joins the worker promptly; the far-future timer never fires
        assert!(
            fired.lock().unwrap().is_empty(),
            "dropping cancels pending timers"
        );
    }

    #[test]
    fn pauses_deadline_across_active_jit_compilation() {
        use ryujinx_common::performance_counter::PerformanceCounter;
        let (fired, on_time_up) = collector();
        let tm = KTimeManager::new(on_time_up);
        let guard = PerformanceCounter::enter_jit_compile();
        tm.schedule_future_invocation(11, Duration::from_millis(20));
        std::thread::sleep(Duration::from_millis(45));
        assert!(
            fired.lock().unwrap().is_empty(),
            "timer must not fire while foreground JIT compilation pauses guest time"
        );
        drop(guard);
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(
            *fired.lock().unwrap(),
            vec![11],
            "timer must fire promptly once guest time resumes after JIT compilation"
        );
    }

    #[test]
    fn stale_filter_skips_already_woken_entries_without_firing() {
        use std::sync::atomic::{AtomicU64, Ordering};

        // Direct heap-level check: `next_deadline_filtering` pops stale entries
        // and clears their `live` record before returning the nearest live wake.
        let mut state = TimerState::new();
        state.schedule(1, 10, 100);
        state.schedule(2, 20, 200);
        state.schedule(3, 30, 300);
        assert_eq!(
            state.next_deadline_filtering(
                |tid, wait_gen| (tid == 1 && wait_gen == 10) || (tid == 2 && wait_gen == 20)
            ),
            Some(300)
        );
        assert!(!state.live.contains_key(&1));
        assert!(!state.live.contains_key(&2));
        assert!(state.live.contains_key(&3));
        let next = state.pop_next().expect("live thread 3");
        assert_eq!((next.thread, next.generation), (3, 30));
        assert_eq!(state.next_deadline_filtering(|_, _| false), None);

        // Worker-thread check: a timer whose generation advances before firing
        // is discarded inside `next_deadline_filtering` and never invokes `on_time_up`.
        let gen1 = Arc::new(AtomicU64::new(1));
        let gen2 = Arc::new(AtomicU64::new(1));
        let fired = Arc::new(Mutex::new(Vec::new()));
        let g1 = Arc::clone(&gen1);
        let g2 = Arc::clone(&gen2);
        let sink = Arc::clone(&fired);
        let tm = KTimeManager::new_with_stale_filter(
            move |tid, wait_gen| match tid {
                1 => g1.load(Ordering::Acquire) != wait_gen,
                2 => g2.load(Ordering::Acquire) != wait_gen,
                _ => false,
            },
            move |tid, wait_gen| sink.lock().expect("fired").push((tid, wait_gen)),
        );
        // Mark thread 1's generation stale immediately after scheduling, while
        // keeping thread 2 live.
        tm.schedule_future_invocation_gen(1, 1, Duration::from_millis(25));
        gen1.store(2, Ordering::Release);
        tm.schedule_future_invocation_gen(2, 1, Duration::from_millis(40));

        std::thread::sleep(Duration::from_millis(160));
        assert_eq!(
            *fired.lock().unwrap(),
            vec![(2, 1)],
            "only the live timer fires; stale timer is filtered before callback"
        );
    }
}
