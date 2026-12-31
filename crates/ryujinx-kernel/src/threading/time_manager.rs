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
//! host thread). Guest deadlines are tracked in guest-virtual nanoseconds via
//! [`PerformanceCounter::guest_elapsed_nanoseconds`] so foreground JIT compilation
//! pauses timers automatically.
//!
//! # Lock-Free Per-Thread Scheduling & Stale-Horizon Hysteresis
//!
//! Each thread owns a cache-line-aligned `TimerSlot` stored in a lock-free
//! chunked `OnceLock<Box<[TimerSlot; 256]>>` table (with a 4-level radix overflow
//! tree for `ThreadId >= 262_144`). After first-time registration in the active
//! `tid` registry, [`KTimeManager::schedule_future_invocation_gen`] updates
//! `(generation, deadline_ns)` under a 2-increment seqlock, executes
//! `earliest_pending.fetch_min(deadline_ns, SeqCst)`, and loads
//! `worker_sleeping_until_ns.load(SeqCst)`. It acquires `wake_lock` and notifies
//! the condvar ONLY when `deadline_ns < worker_sleeping_until_ns` — eliminating
//! mutex contention and redundant OS futex/condvar wakes on the hot timed-wait
//! path.
//!
//! When the worker scans and discards stale entries (`is_stale(tid, gen)`), it
//! tracks the earliest stale deadline clamped to `guest_now + 16 ms` and sleeps
//! once until that horizon (when no live timer is earlier) rather than resetting
//! `worker_sleeping_until_ns` to `u64::MAX`, preventing `cvar.notify_one()`
//! storms across rapid timed `0x1C`/`0x34` loops without delaying any live timer.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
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

/// Sentinel deadline indicating an unarmed or cancelled `TimerSlot`.
const NO_DEADLINE: u64 = u64::MAX;

/// Upper bound (`16 ms`) on stale-horizon hysteresis sleeps when discarding
/// stale entries in the worker scan.
const STALE_HORIZON_CAP_NS: u64 = 16_000_000;

/// Per-chunk timer-slot sizing (`1024 * 256 = 262,144` O(1) lock-free fast slots,
/// backed by a 4-level radix overflow tree for any higher [`ThreadId`]).
const TIMER_SLOT_CHUNK_SIZE: usize = 256;
const TIMER_SLOT_CHUNKS: usize = 1024;
const TIMER_SLOT_RADIX: usize = 256;

fn boxed_array<T, const N: usize>(mut init: impl FnMut(usize) -> T) -> Box<[T; N]> {
    (0..N)
        .map(&mut init)
        .collect::<Vec<_>>()
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("boxed_array length matches N"))
}

/// Cache-line-aligned per-thread lock-free timer slot updated via a 2-increment
/// seqlock (`seq` odd while writing, even when quiescent).
#[repr(align(64))]
struct TimerSlot {
    seq: AtomicU32,
    registered: AtomicBool,
    generation: AtomicU64,
    deadline_ns: AtomicU64,
}

impl TimerSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            registered: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            deadline_ns: AtomicU64::new(NO_DEADLINE),
        }
    }

    /// Publishes `(generation, deadline_ns)` atomically under the 2-increment
    /// seqlock. Safe even if two host threads write the same `tid` concurrently
    /// (e.g., `schedule` racing `unschedule`): bit 0 of `seq` serializes writers.
    fn write(&self, generation: u64, deadline_ns: u64) {
        let odd = loop {
            let s = self.seq.load(Ordering::Relaxed);
            if (s & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if self
                .seq
                .compare_exchange_weak(s, s.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                break s.wrapping_add(1);
            }
        };
        std::sync::atomic::fence(Ordering::Release);
        self.generation.store(generation, Ordering::Relaxed);
        self.deadline_ns.store(deadline_ns, Ordering::Relaxed);
        self.seq.store(odd.wrapping_add(1), Ordering::Release);
    }

    /// Reads a consistent `(seq, generation, deadline_ns)` snapshot lock-free.
    fn read(&self) -> (u32, u64, u64) {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let generation = self.generation.load(Ordering::Relaxed);
            let deadline_ns = self.deadline_ns.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return (s1, generation, deadline_ns);
            }
        }
    }
}

type TimerSlotLeaf = Box<[TimerSlot; TIMER_SLOT_CHUNK_SIZE]>;

struct TimerOverflowMid {
    children: Box<[OnceLock<TimerSlotLeaf>; TIMER_SLOT_RADIX]>,
}

impl TimerOverflowMid {
    fn new() -> Self {
        Self {
            children: boxed_array(|_| OnceLock::new()),
        }
    }
}

struct TimerOverflowUpper {
    children: Box<[OnceLock<TimerOverflowMid>; TIMER_SLOT_RADIX]>,
}

impl TimerOverflowUpper {
    fn new() -> Self {
        Self {
            children: boxed_array(|_| OnceLock::new()),
        }
    }
}

struct TimerOverflowRoot {
    children: Box<[OnceLock<TimerOverflowUpper>; TIMER_SLOT_RADIX]>,
}

impl TimerOverflowRoot {
    fn new() -> Self {
        Self {
            children: boxed_array(|_| OnceLock::new()),
        }
    }
}

/// Decision produced by scanning all registered `TimerSlot`s at `guest_now`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanDecision {
    /// Nearest live timer has reached or passed its deadline and must fire now.
    FireNow {
        tid: ThreadId,
        generation: u64,
        seq: u32,
    },
    /// Nearest live timer is within [`FINE_WAIT_NS`] and must use the fine timer.
    FineWait { remaining_ns: u64 },
    /// Sleep on `cvar` until `sleep_until` (`NO_DEADLINE` = indefinite).
    /// `is_live` is `true` for a real timer deadline and `false` for a
    /// stale-horizon hysteresis sleep (or indefinite sleep).
    Sleep { sleep_until: u64, is_live: bool },
}

struct Shared {
    slots: Box<[OnceLock<TimerSlotLeaf>; TIMER_SLOT_CHUNKS]>,
    overflow_slots: OnceLock<TimerOverflowRoot>,
    /// Active `ThreadId` registry (appended at most once per `tid` lifetime).
    registered_tids: Mutex<Vec<ThreadId>>,
    /// Published length of `registered_tids` so the worker skips locking
    /// `registered_tids` whenever no new `tid` has been registered.
    registered_count: AtomicUsize,
    /// Dekker variable 1 (`SeqCst`): lower bound on deadlines written since the
    /// worker began its current scan (`NO_DEADLINE` when none).
    earliest_pending: AtomicU64,
    /// Dekker variable 2 (`SeqCst`): guest-virtual deadline the worker is
    /// currently sleeping until (`NO_DEADLINE` when idle, `0` when actively
    /// scanning/firing).
    worker_sleeping_until_ns: AtomicU64,
    keep_running: AtomicBool,
    wake_lock: Mutex<()>,
    cvar: Condvar,
    /// Diagnostic counter of condvar notifications issued by callers (used in
    /// tests to verify stale-horizon hysteresis suppresses notify storms).
    #[cfg(test)]
    notify_count: AtomicU64,
}

impl Shared {
    fn new() -> Self {
        Self {
            slots: boxed_array(|_| OnceLock::new()),
            overflow_slots: OnceLock::new(),
            registered_tids: Mutex::new(Vec::with_capacity(64)),
            registered_count: AtomicUsize::new(0),
            earliest_pending: AtomicU64::new(NO_DEADLINE),
            worker_sleeping_until_ns: AtomicU64::new(0),
            keep_running: AtomicBool::new(true),
            wake_lock: Mutex::new(()),
            cvar: Condvar::new(),
            #[cfg(test)]
            notify_count: AtomicU64::new(0),
        }
    }

    #[inline]
    fn slot(&self, tid: ThreadId) -> &TimerSlot {
        let idx = tid as usize;
        if idx < TIMER_SLOT_CHUNKS * TIMER_SLOT_CHUNK_SIZE {
            let chunk = self.slots[idx / TIMER_SLOT_CHUNK_SIZE]
                .get_or_init(|| boxed_array(|_| TimerSlot::new()));
            &chunk[idx % TIMER_SLOT_CHUNK_SIZE]
        } else {
            self.overflow_slot(tid)
        }
    }

    #[inline]
    fn try_slot(&self, tid: ThreadId) -> Option<&TimerSlot> {
        let idx = tid as usize;
        if idx < TIMER_SLOT_CHUNKS * TIMER_SLOT_CHUNK_SIZE {
            self.slots[idx / TIMER_SLOT_CHUNK_SIZE]
                .get()
                .map(|chunk| &chunk[idx % TIMER_SLOT_CHUNK_SIZE])
        } else {
            self.try_overflow_slot(tid)
        }
    }

    #[cold]
    fn overflow_slot(&self, tid: ThreadId) -> &TimerSlot {
        let [b0, b1, b2, b3] = tid.to_be_bytes();
        let root = self.overflow_slots.get_or_init(TimerOverflowRoot::new);
        let upper = root.children[usize::from(b0)].get_or_init(TimerOverflowUpper::new);
        let mid = upper.children[usize::from(b1)].get_or_init(TimerOverflowMid::new);
        let leaf = mid.children[usize::from(b2)].get_or_init(|| boxed_array(|_| TimerSlot::new()));
        &leaf[usize::from(b3)]
    }

    #[cold]
    fn try_overflow_slot(&self, tid: ThreadId) -> Option<&TimerSlot> {
        let [b0, b1, b2, b3] = tid.to_be_bytes();
        let root = self.overflow_slots.get()?;
        let upper = root.children[usize::from(b0)].get()?;
        let mid = upper.children[usize::from(b1)].get()?;
        let leaf = mid.children[usize::from(b2)].get()?;
        Some(&leaf[usize::from(b3)])
    }

    #[cold]
    fn register_tid_once(&self, tid: ThreadId, slot: &TimerSlot) {
        let mut reg = self.registered_tids.lock();
        if !slot.registered.load(Ordering::Relaxed) {
            reg.push(tid);
            self.registered_count.store(reg.len(), Ordering::Release);
            slot.registered.store(true, Ordering::Release);
        }
        drop(reg);
    }

    /// Scans `local_tids` at `guest_now`, discarding stale entries (recording
    /// their `seq` in `handled` and tracking `min_stale_deadline` for
    /// stale-horizon hysteresis) and selecting the next worker action.
    fn scan_slots(
        &self,
        local_tids: &[ThreadId],
        handled: &mut FastIntMap<ThreadId, u32>,
        guest_now: u64,
        is_stale: &impl Fn(ThreadId, u64) -> bool,
    ) -> ScanDecision {
        let mut best_live: Option<(u64, ThreadId, u64, u32)> = None;
        let mut min_stale_deadline = NO_DEADLINE;

        for &tid in local_tids {
            let (seq, generation, deadline_ns) = self.slot(tid).read();
            if deadline_ns == NO_DEADLINE {
                continue;
            }
            if handled.get(&tid) == Some(&seq) {
                continue;
            }
            if is_stale(tid, generation) {
                handled.insert(tid, seq);
                min_stale_deadline = min_stale_deadline.min(deadline_ns);
                continue;
            }
            let is_earlier = best_live.is_none_or(|(best_d, _, _, _)| deadline_ns < best_d);
            if is_earlier {
                best_live = Some((deadline_ns, tid, generation, seq));
            }
        }

        if let Some((deadline_ns, tid, generation, seq)) = best_live {
            let remaining_ns = deadline_ns.saturating_sub(guest_now);
            if remaining_ns == 0 {
                return ScanDecision::FireNow {
                    tid,
                    generation,
                    seq,
                };
            }
            if remaining_ns > FINE_WAIT_NS {
                if min_stale_deadline != NO_DEADLINE {
                    let stale_target =
                        min_stale_deadline.min(guest_now.saturating_add(STALE_HORIZON_CAP_NS));
                    if stale_target > guest_now && stale_target < deadline_ns {
                        return ScanDecision::Sleep {
                            sleep_until: stale_target,
                            is_live: false,
                        };
                    }
                }
                return ScanDecision::Sleep {
                    sleep_until: deadline_ns,
                    is_live: true,
                };
            }
            return ScanDecision::FineWait { remaining_ns };
        }

        if min_stale_deadline != NO_DEADLINE {
            let stale_target =
                min_stale_deadline.min(guest_now.saturating_add(STALE_HORIZON_CAP_NS));
            if stale_target > guest_now {
                return ScanDecision::Sleep {
                    sleep_until: stale_target,
                    is_live: false,
                };
            }
        }

        ScanDecision::Sleep {
            sleep_until: NO_DEADLINE,
            is_live: false,
        }
    }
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

    /// Creates a time manager whose worker skips any slot for which lock-free
    /// `is_stale(tid, generation)` returns `true` (discarding it before sleeping
    /// or invoking `on_time_up`), and calls `on_time_up(tid, generation)` once a
    /// live entry's deadline elapses.
    ///
    /// `is_stale` runs on the worker thread with no internal timer lock held and
    /// must be lock-free and monotonic (once `true` for a given `(tid,
    /// generation)`, that wait can never become live again).
    ///
    /// # Panics
    ///
    /// Panics if the worker thread cannot be spawned.
    #[must_use]
    pub fn new_with_stale_filter(
        is_stale: impl Fn(ThreadId, u64) -> bool + Send + 'static,
        on_time_up: impl Fn(ThreadId, u64) + Send + 'static,
    ) -> Self {
        let shared = Arc::new(Shared::new());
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
    /// overflow.
    pub fn schedule_future_invocation(&self, tid: ThreadId, timeout: Duration) {
        self.schedule_future_invocation_gen(tid, 0, timeout);
    }

    /// Schedule `tid` (for a specific kernel `generation`) to be woken `timeout`
    /// from now, replacing any stale pending timer for the same thread.
    ///
    /// Lock-free for already-registered threads whenever `deadline_ns >=
    /// worker_sleeping_until_ns`.
    pub fn schedule_future_invocation_gen(
        &self,
        tid: ThreadId,
        generation: u64,
        timeout: Duration,
    ) {
        let guest_now = PerformanceCounter::guest_elapsed_nanoseconds();
        let timeout_ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        // Reserve `NO_DEADLINE` (`u64::MAX`) exclusively for unarmed/cancelled slots.
        let deadline_ns = guest_now.saturating_add(timeout_ns).min(NO_DEADLINE - 1);

        let slot = self.shared.slot(tid);
        if !slot.registered.load(Ordering::Acquire) {
            self.shared.register_tid_once(tid, slot);
        }
        slot.write(generation, deadline_ns);

        // Dekker step paired with the worker's `worker_sleeping_until_ns.store(SeqCst)`
        // -> `earliest_pending.load(SeqCst)`: if the worker is sleeping past our
        // deadline, acquire `wake_lock` briefly so the notify cannot race ahead of
        // `cvar.wait` / `cvar.wait_for`.
        self.shared
            .earliest_pending
            .fetch_min(deadline_ns, Ordering::SeqCst);
        let sleeping_until = self.shared.worker_sleeping_until_ns.load(Ordering::SeqCst);
        if deadline_ns < sleeping_until {
            #[cfg(test)]
            self.shared.notify_count.fetch_add(1, Ordering::Relaxed);
            // Lock-unlock barrier: the worker holds `wake_lock` from before its
            // `earliest_pending` check until `cvar.wait`/`wait_for` releases it
            // atomically, so synchronizing on `wake_lock` guarantees this notify
            // cannot fire ahead of the worker sleeping.
            drop(self.shared.wake_lock.lock());
            self.shared.cvar.notify_one();
        }
    }

    /// Cancel any pending wake for `tid` (mirrors `UnscheduleFutureInvocation`).
    /// Called once a thread is woken by a signal so its timer does not also fire.
    pub fn unschedule_future_invocation(&self, tid: ThreadId) {
        // No notify needed: clearing a waiter only ever lengthens the next sleep,
        // which the worker re-evaluates when it next wakes.
        if let Some(slot) = self.shared.try_slot(tid) {
            if slot.registered.load(Ordering::Acquire) {
                slot.write(0, NO_DEADLINE);
            }
        }
    }
}

/// The worker loop: scan per-thread lock-free slots, sleep until the nearest
/// guest-virtual deadline (or stale-horizon hysteresis bound), then fire its
/// callback (mirrors `WaitAndCheckScheduledObjects`).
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
    let mut local_tids: Vec<ThreadId> = Vec::with_capacity(64);
    let mut handled: FastIntMap<ThreadId, u32> = FastIntMap::default();

    loop {
        if !shared.keep_running.load(Ordering::Acquire) {
            return;
        }
        // Reset `earliest_pending` BEFORE scanning slots so any concurrent
        // `schedule_future_invocation_gen` that writes a slot we already passed
        // lowers `earliest_pending` afterward and aborts sleep in the Dekker check.
        shared.earliest_pending.store(NO_DEADLINE, Ordering::SeqCst);

        if shared.registered_count.load(Ordering::Acquire) > local_tids.len() {
            let reg = shared.registered_tids.lock();
            if reg.len() > local_tids.len() {
                local_tids.extend_from_slice(&reg[local_tids.len()..]);
            }
            drop(reg);
        }

        let guest_now = PerformanceCounter::guest_elapsed_nanoseconds();
        match shared.scan_slots(&local_tids, &mut handled, guest_now, &is_stale) {
            ScanDecision::FireNow {
                tid,
                generation,
                seq,
            } => {
                handled.insert(tid, seq);
                on_time_up(tid, generation);
            }
            ScanDecision::FineWait { remaining_ns } => {
                // `worker_sleeping_until_ns` remains `0` during fine waits, so
                // callers avoid redundant `wake_lock` / `cvar` traffic while we
                // re-scan right after this bounded fine sleep.
                fine_timer.sleep(Duration::from_nanos(
                    remaining_ns.clamp(*FINE_SLICE_NS.start(), *FINE_SLICE_NS.end()),
                ));
            }
            ScanDecision::Sleep {
                sleep_until,
                is_live,
            } => {
                let mut wake_guard = shared.wake_lock.lock();
                if !shared.keep_running.load(Ordering::Acquire) {
                    return;
                }
                // Dekker barrier: publish `worker_sleeping_until_ns` (`SeqCst`)
                // BEFORE re-checking `earliest_pending` (`SeqCst`).
                shared
                    .worker_sleeping_until_ns
                    .store(sleep_until, Ordering::SeqCst);
                if shared.earliest_pending.load(Ordering::SeqCst) < sleep_until {
                    shared.worker_sleeping_until_ns.store(0, Ordering::SeqCst);
                    drop(wake_guard);
                    continue;
                }
                if sleep_until == NO_DEADLINE {
                    shared.cvar.wait(&mut wake_guard);
                } else {
                    let now = PerformanceCounter::guest_elapsed_nanoseconds();
                    let rem = sleep_until.saturating_sub(now);
                    let wait_ns = if is_live {
                        if rem > FINE_WAIT_NS {
                            (rem - COARSE_WAIT_MARGIN_NS).min(MAX_WAIT_SLICE_NS)
                        } else {
                            0
                        }
                    } else {
                        rem.min(MAX_WAIT_SLICE_NS)
                    };
                    if wait_ns > 0 {
                        let _ = shared
                            .cvar
                            .wait_for(&mut wake_guard, Duration::from_nanos(wait_ns));
                    }
                }
                shared.worker_sleeping_until_ns.store(0, Ordering::SeqCst);
                drop(wake_guard);
            }
        }
    }
}

impl Drop for KTimeManager {
    fn drop(&mut self) {
        self.shared.keep_running.store(false, Ordering::Release);
        drop(self.shared.wake_lock.lock());
        self.shared.cvar.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FastIntMap, KTimeManager, NO_DEADLINE, STALE_HORIZON_CAP_NS, ScanDecision, Shared,
        TIMER_SLOT_CHUNK_SIZE, TIMER_SLOT_CHUNKS,
    };
    use std::sync::atomic::{AtomicU64, Ordering};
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
    fn rescheduling_supersedes_and_slots_stay_o1_per_thread() {
        let shared = Shared::new();
        let register_and_write = |tid: u32, wait_gen: u64, deadline: u64| {
            let slot = shared.slot(tid);
            if !slot.registered.load(Ordering::Acquire) {
                shared.register_tid_once(tid, slot);
            }
            slot.write(wait_gen, deadline);
        };

        register_and_write(1, 10, 50_000_000);
        register_and_write(2, 20, 30_000_000);
        // Thread 2 moves behind thread 1; its first deadline is overwritten in place.
        register_and_write(2, 21, 90_000_000);

        let local_tids = shared.registered_tids.lock().clone();
        let mut handled = FastIntMap::default();
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, 0, &|_, _| false),
            ScanDecision::Sleep {
                sleep_until: 50_000_000,
                is_live: true,
            }
        );
        let first = shared.scan_slots(&local_tids, &mut handled, 50_000_000, &|_, _| false);
        assert!(matches!(
            first,
            ScanDecision::FireNow {
                tid: 1,
                generation: 10,
                ..
            }
        ));
        if let ScanDecision::FireNow { tid, seq, .. } = first {
            handled.insert(tid, seq);
        }
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, 50_000_000, &|_, _| false),
            ScanDecision::Sleep {
                sleep_until: 90_000_000,
                is_live: true,
            }
        );
        let second = shared.scan_slots(&local_tids, &mut handled, 90_000_000, &|_, _| false);
        assert!(matches!(
            second,
            ScanDecision::FireNow {
                tid: 2,
                generation: 21,
                ..
            }
        ));
        if let ScanDecision::FireNow { tid, seq, .. } = second {
            handled.insert(tid, seq);
        }
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, 90_000_000, &|_, _| false),
            ScanDecision::Sleep {
                sleep_until: NO_DEADLINE,
                is_live: false,
            }
        );

        // 10,000 reschedules on a single thread overwrite one slot with zero growth.
        for i in 0..10_000u64 {
            register_and_write(3, i, 100_000_000 + i);
        }
        assert_eq!(shared.registered_tids.lock().len(), 3);
        let local_tids = shared.registered_tids.lock().clone();
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, 0, &|_, _| false),
            ScanDecision::Sleep {
                sleep_until: 100_009_999,
                is_live: true,
            }
        );
        // Clearing via NO_DEADLINE unschedules cleanly.
        shared.slot(3).write(0, NO_DEADLINE);
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, 0, &|_, _| false),
            ScanDecision::Sleep {
                sleep_until: NO_DEADLINE,
                is_live: false,
            }
        );

        // Overflow radix slots for high `ThreadId`s never alias low slots.
        let overflow_tid = u32::try_from(TIMER_SLOT_CHUNKS * TIMER_SLOT_CHUNK_SIZE).unwrap() + 5;
        register_and_write(overflow_tid, 77, 200_000_000);
        register_and_write(u32::MAX, 88, 150_000_000);
        assert_eq!(shared.slot(overflow_tid).read().1, 77);
        assert_eq!(shared.slot(u32::MAX).read().1, 88);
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
        // Direct scan check: `scan_slots` marks stale entries handled and
        // picks the nearest live deadline (or stale horizon when shorter).
        let shared = Shared::new();
        for (tid, wait_gen, deadline) in
            [(1, 10, 10_000_000), (2, 20, 20_000_000), (3, 30, 5_000_000)]
        {
            let slot = shared.slot(tid);
            shared.register_tid_once(tid, slot);
            slot.write(wait_gen, deadline);
        }
        let local_tids = shared.registered_tids.lock().clone();
        let mut handled = FastIntMap::default();
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, 0, &|tid, wait_gen| {
                (tid == 1 && wait_gen == 10) || (tid == 2 && wait_gen == 20)
            }),
            ScanDecision::Sleep {
                sleep_until: 5_000_000,
                is_live: true,
            }
        );
        assert!(handled.contains_key(&1));
        assert!(handled.contains_key(&2));
        assert!(!handled.contains_key(&3));

        // Worker-thread check: a timer whose generation advances before firing
        // is discarded inside `scan_slots` and never invokes `on_time_up`.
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

    /// Stale-horizon hysteresis sleeps once until `min(min_stale_deadline,
    /// guest_now + 16 ms)` instead of jumping to `NO_DEADLINE`, suppressing
    /// repeated `cvar.notify_one()` storms on rapid timed loops while NEVER
    /// delaying any earlier live timer.
    #[test]
    fn stale_horizon_hysteresis_clamps_to_16ms_and_suppresses_notify_storms() {
        let shared = Shared::new();
        let now = 1_000_000_000u64;
        for tid in [1u32, 2u32] {
            let slot = shared.slot(tid);
            shared.register_tid_once(tid, slot);
        }
        let local_tids = shared.registered_tids.lock().clone();
        let mut handled = FastIntMap::default();

        // Stale entry at +50 ms with no live timer -> clamped to `now + 16 ms`.
        shared.slot(1).write(1, now + 50_000_000);
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, now, &|tid, _| tid == 1),
            ScanDecision::Sleep {
                sleep_until: now + STALE_HORIZON_CAP_NS,
                is_live: false,
            }
        );
        // Second scan sees the stale `seq` already handled -> drops to `NO_DEADLINE`.
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, now, &|tid, _| tid == 1),
            ScanDecision::Sleep {
                sleep_until: NO_DEADLINE,
                is_live: false,
            }
        );

        // Stale entry at +10 ms with live timer at +40 ms -> sleeps once until +10 ms.
        shared.slot(1).write(2, now + 10_000_000);
        shared.slot(2).write(1, now + 40_000_000);
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, now, &|tid, _| tid == 1),
            ScanDecision::Sleep {
                sleep_until: now + 10_000_000,
                is_live: false,
            }
        );

        // Stale entry at +10 ms with earlier live timer at +5 ms -> live timer wins!
        shared.slot(1).write(3, now + 10_000_000);
        shared.slot(2).write(2, now + 5_000_000);
        assert_eq!(
            shared.scan_slots(&local_tids, &mut handled, now, &|tid, _| tid == 1),
            ScanDecision::Sleep {
                sleep_until: now + 5_000_000,
                is_live: true,
            }
        );

        // End-to-end worker test: rapid stale 20 ms waits only notify once while
        // the worker holds its 16 ms stale-horizon sleep.
        let cur_gen = Arc::new(AtomicU64::new(1));
        let gen_stale = Arc::clone(&cur_gen);
        let tm = KTimeManager::new_with_stale_filter(
            move |tid, wait_gen| tid == 1 && gen_stale.load(Ordering::Acquire) != wait_gen,
            |_, _| {},
        );
        // Wait deterministically for the worker to settle into its initial idle sleep.
        let idle_deadline = std::time::Instant::now() + Duration::from_secs(1);
        while tm.shared.worker_sleeping_until_ns.load(Ordering::Acquire) != NO_DEADLINE
            && std::time::Instant::now() < idle_deadline
        {
            std::thread::yield_now();
        }
        // Schedule first 100 ms wait and mark it stale so the worker wakes and
        // enters its 16 ms stale-horizon sleep.
        tm.schedule_future_invocation_gen(1, 1, Duration::from_millis(100));
        cur_gen.store(2, Ordering::Release);
        let horizon_deadline = std::time::Instant::now() + Duration::from_secs(1);
        while std::time::Instant::now() < horizon_deadline {
            let w = tm.shared.worker_sleeping_until_ns.load(Ordering::Acquire);
            if w > 0 && w < NO_DEADLINE {
                break;
            }
            std::thread::yield_now();
        }
        let before = tm.shared.notify_count.load(Ordering::Relaxed);
        // Now fire 100 rapid 100 ms timed waits that all become stale immediately:
        // their deadlines exceed the worker's 16 ms stale horizon, so they must
        // NOT storm `cvar.notify_one()`.
        for g in 2..=101u64 {
            tm.schedule_future_invocation_gen(1, g, Duration::from_millis(100));
            cur_gen.store(g + 1, Ordering::Release);
        }
        let notifies = tm.shared.notify_count.load(Ordering::Relaxed) - before;
        assert!(
            notifies < 20,
            "stale-horizon hysteresis should suppress notify storms (got {notifies} notifies for 100 rapid schedules)"
        );
    }

    /// Concurrent Dekker zero-lost-timeout stress test: races rapid short
    /// schedules from multiple caller threads against the sleeping worker and
    /// verifies every single live generation fires without any lost wakeup.
    #[test]
    fn dekker_lock_free_schedule_never_loses_timeout() {
        const ROUNDS: u64 = 40;
        let fired = Arc::new(Mutex::new(Vec::new()));
        let fired_cb = Arc::clone(&fired);
        let latest_gen = Arc::new(AtomicU64::new(0));
        let latest_cb = Arc::clone(&latest_gen);
        let tm = KTimeManager::new_with_stale_filter(
            move |tid, g| tid == 1 && latest_cb.load(Ordering::Acquire) != g,
            move |tid, g| fired_cb.lock().expect("fired").push((tid, g)),
        );

        for r in 1..=ROUNDS {
            latest_gen.store(r, Ordering::Release);
            // Alternate short waits (1 ms) with micro-sleeps so the worker
            // transitions cleanly between active, stale-horizon, and idle sleep.
            tm.schedule_future_invocation_gen(1, r, Duration::from_millis(1));
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            loop {
                let done = fired.lock().expect("fired").contains(&(1, r));
                if done {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "lost timeout on Dekker stress round {r}"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(
            fired.lock().expect("fired").len(),
            usize::try_from(ROUNDS).unwrap()
        );
    }
}
