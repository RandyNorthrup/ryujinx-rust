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

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ryujinx_common::performance_counter::PerformanceCounter;

use super::ThreadId;

/// Maximum per-wait condvar timeout so huge guest deadlines never overflow OS
/// wait primitives while still waking promptly when new timers are scheduled.
const MAX_WAIT_SLICE_NS: u64 = 1_000_000_000;

/// A scheduled wake: fire for `thread` (at `generation`) once
/// [`PerformanceCounter::guest_elapsed_nanoseconds`] reaches `deadline_guest_ns`.
/// Mirrors the original's private `WaitingObject`.
struct WaitingObject {
    deadline_guest_ns: u64,
    thread: ThreadId,
    generation: u64,
}

struct TimerState {
    waiters: Vec<WaitingObject>,
    keep_running: bool,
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
        let shared = Arc::new(Shared {
            state: Mutex::new(TimerState {
                waiters: Vec::new(),
                keep_running: true,
            }),
            cvar: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("HLE.TimeManager".into())
            .spawn(move || run(&worker_shared, on_time_up))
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
        {
            let mut state = self.shared.state.lock().expect("timer state");
            state.waiters.retain(|w| w.thread != tid);
            state.waiters.push(WaitingObject {
                deadline_guest_ns,
                thread: tid,
                generation,
            });
        }
        // Wake the worker so it re-computes the nearest deadline.
        self.shared.cvar.notify_one();
    }

    /// Cancel any pending wake for `tid` (mirrors `UnscheduleFutureInvocation`).
    /// Called once a thread is woken by a signal so its timer does not also fire.
    ///
    /// # Panics
    ///
    /// Panics if the timer state lock is poisoned (a worker-thread panic).
    pub fn unschedule_future_invocation(&self, tid: ThreadId) {
        let mut state = self.shared.state.lock().expect("timer state");
        state.waiters.retain(|w| w.thread != tid);
        // No notify needed: removing a waiter only ever lengthens the next sleep,
        // which the worker re-evaluates when it next wakes.
    }
}

/// Index and guest-virtual deadline of the nearest-deadline waiter (mirrors
/// `GetNextWaitingObject`).
fn next_deadline(state: &TimerState) -> Option<(usize, u64)> {
    state
        .waiters
        .iter()
        .enumerate()
        .min_by_key(|(_, w)| w.deadline_guest_ns)
        .map(|(i, w)| (i, w.deadline_guest_ns))
}

/// The worker loop: sleep until the nearest guest-virtual deadline, then fire
/// its callback (mirrors `WaitAndCheckScheduledObjects`).
///
/// Because [`PerformanceCounter::guest_elapsed_nanoseconds`] never advances
/// faster than 1:1 wall time (and pauses during foreground Tier-0 JIT
/// compilation), sleeping for `deadline_guest_ns - guest_now` never wakes early
/// and automatically defers timers across cold-boot JIT bursts without polling.
fn run(shared: &Arc<Shared>, on_time_up: impl Fn(ThreadId, u64)) {
    let mut state = shared.state.lock().expect("timer state");
    loop {
        if !state.keep_running {
            return;
        }
        match next_deadline(&state) {
            None => {
                // Nothing scheduled: sleep until a schedule (or stop) notifies us.
                state = shared.cvar.wait(state).expect("timer wait");
            }
            Some((idx, deadline_guest_ns)) => {
                let guest_now = PerformanceCounter::guest_elapsed_nanoseconds();
                if deadline_guest_ns > guest_now {
                    let wait_ns = (deadline_guest_ns - guest_now).min(MAX_WAIT_SLICE_NS);
                    let (next_state, _) = shared
                        .cvar
                        .wait_timeout(state, Duration::from_nanos(wait_ns))
                        .expect("timer wait_timeout");
                    state = next_state;
                } else {
                    let waiter = state.waiters.swap_remove(idx);
                    // Fire with the lock released: the callback may take the kernel
                    // lock / unpark, and must not contend the timer's own state.
                    drop(state);
                    on_time_up(waiter.thread, waiter.generation);
                    state = shared.state.lock().expect("timer state");
                }
            }
        }
    }
}

impl Drop for KTimeManager {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().expect("timer state");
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
    use super::KTimeManager;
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
}
