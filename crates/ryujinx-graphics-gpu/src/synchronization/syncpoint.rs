// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use super::SyncpointWaiterHandle;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// A registered waiter and the token that identifies it.
struct Waiter {
    token: u64,
    handle: SyncpointWaiterHandle,
}

/// Sentinel in `WaiterAndPublishState::min_waiter_threshold` indicating no
/// cached fast-skip threshold is active (empty queue, exact `u32::MAX`
/// threshold, already-expired waiter, or wrap-around distance `>= 0x4000_0000`).
/// Forces the slow `waiters.lock()` check whenever `waiter_count != 0`.
const MIN_THRESHOLD_FALLBACK: u32 = u32::MAX;

/// Bit 32 of `WaiterAndPublishState::publish_state`: a value has been published at least once.
const PUBLISH_HAS_VALUE: u64 = 1u64 << 32;
/// Bit 33 of `WaiterAndPublishState::publish_state`: uncontended lock-free publisher owns the observer.
const PUBLISH_BUSY: u64 = 1u64 << 33;
/// Bit 34 of `WaiterAndPublishState::publish_state`: contended/forced `publish_lock` holder owns the observer.
const PUBLISH_LOCKED: u64 = 1u64 << 34;
/// Exclusivity mask in `WaiterAndPublishState::publish_state` preventing concurrent observer invocations.
const PUBLISH_ACTIVE_MASK: u64 = PUBLISH_BUSY | PUBLISH_LOCKED;

/// RAII guard restoring `publish_state` if an observer panics mid-publish.
struct PublishGuard<'a> {
    state: &'a AtomicU64,
    rollback: u64,
    committed: bool,
}

impl Drop for PublishGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            self.state.store(self.rollback, Ordering::Release);
        }
    }
}

/// Cache-line-aligned wrapper isolating hot atomics from waiter/observer
/// metadata so frequent GPU syncpoint increments avoid cross-core false sharing.
#[repr(align(64))]
struct CacheAligned<T>(T);

/// Waiter fast-path and observer publish state placed on a separate 64-byte
/// cache line from `Syncpoint::value`.
struct WaiterAndPublishState {
    /// Live count of entries in `waiters`, paired with `value` and
    /// `min_waiter_threshold` via `SeqCst` Dekker ordering so
    /// `Syncpoint::increment_and_publish` skips locking `waiters` when no
    /// waiter is registered or when the earliest registered threshold is not
    /// yet reached.
    waiter_count: AtomicUsize,
    /// Cached earliest upcoming waiter threshold ahead of `value` in modular
    /// `u32` order, or `MIN_THRESHOLD_FALLBACK` when empty / ambiguous / near
    /// wrap boundary. Written exclusively under `waiters.lock()` and paired
    /// with `value` via `SeqCst` Dekker ordering.
    min_waiter_threshold: AtomicU32,
    /// Packed monotonic publish state: bits `0..32` store the last published
    /// `u32` value, bit 32 is `PUBLISH_HAS_VALUE`, bit 33 is `PUBLISH_BUSY`,
    /// and bit 34 is `PUBLISH_LOCKED`. Allows uncontended single-writer
    /// increments to publish without locking `publish_lock`.
    publish_state: AtomicU64,
    waiters: Mutex<Vec<Waiter>>,
    /// Token of the next waiter. Never reused, unlike positions in `waiters`.
    next_token: AtomicU64,
    /// Slow-path mutex serializing contended or forced observer publications.
    publish_lock: Mutex<()>,
}

/// A GPU hardware syncpoint.
///
/// Tracks a monotonically incrementing value and fires callbacks when
/// registered thresholds are reached. The value wraps around, so thresholds up
/// to half of its range ahead of it count as not reached yet.
pub struct Syncpoint {
    /// Syncpoint ID.
    pub id: u32,
    /// Who made the last increments, see [`IncrementRun`].
    last_run: AtomicU64,
    /// Hot monotonically incrementing syncpoint counter, isolated on its own
    /// 64-byte cache line from `waiter_and_publish`.
    value: CacheAligned<AtomicU32>,
    /// Waiter registration and SHM observer publication state on a separate
    /// 64-byte cache line from `value`.
    waiter_and_publish: CacheAligned<WaiterAndPublishState>,
}

/// Identifies who increments a syncpoint, so that whoever waits for it can tell
/// whether it was signaled by anyone else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncpointOrigin(u32);

impl SyncpointOrigin {
    /// Anyone without an origin of their own, such as the guest CPU.
    pub const OTHER: Self = Self(0);

    /// Returns an origin that is different from all others.
    #[must_use]
    pub fn unique() -> Self {
        static LAST: AtomicU32 = AtomicU32::new(0);
        Self(LAST.fetch_add(1, Ordering::Relaxed) + 1)
    }
}

/// A run of syncpoint increments that were all made by the same origin.
///
/// As long as this stays the same, nobody but [`Self::origin`] has incremented the
/// syncpoint. Every increment by [`SyncpointOrigin::OTHER`] is a run of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IncrementRun(u64);

impl IncrementRun {
    /// Returns who made the increments.
    #[must_use]
    pub const fn origin(self) -> SyncpointOrigin {
        SyncpointOrigin(self.0 as u32)
    }

    /// Returns the run that an increment by `origin` belongs to if it follows this one.
    const fn followed_by(self, origin: SyncpointOrigin) -> Self {
        if origin.0 != SyncpointOrigin::OTHER.0 && origin.0 == self.origin().0 {
            return self;
        }
        let index = (self.0 >> 32) as u32;
        Self(((index.wrapping_add(1) as u64) << 32) | origin.0 as u64)
    }
}

/// Whether a syncpoint at `value` reached `threshold`, wrap-around included.
const fn is_threshold_reached(value: u32, threshold: u32) -> bool {
    value.wrapping_sub(threshold) < 0x8000_0000
}

impl Syncpoint {
    /// Creates a new syncpoint with the given ID.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self {
            id,
            last_run: AtomicU64::new(0),
            value: CacheAligned(AtomicU32::new(0)),
            waiter_and_publish: CacheAligned(WaiterAndPublishState {
                waiter_count: AtomicUsize::new(0),
                min_waiter_threshold: AtomicU32::new(MIN_THRESHOLD_FALLBACK),
                publish_state: AtomicU64::new(0),
                waiters: Mutex::new(Vec::new()),
                next_token: AtomicU64::new(0),
                publish_lock: Mutex::new(()),
            }),
        }
    }

    /// Computes the earliest upcoming waiter threshold ahead of `base` in
    /// modular `u32` order, or [`MIN_THRESHOLD_FALLBACK`] if empty, if any
    /// waiter is already reached at `base`, if any threshold lies at distance
    /// `>= 0x4000_0000` (safety margin below half-range), or if the earliest
    /// threshold equals [`MIN_THRESHOLD_FALLBACK`].
    fn compute_min_threshold(waiters: &[Waiter], extra: Option<u32>, base: u32) -> u32 {
        let mut best_dist = u32::MAX;
        let mut best_threshold = MIN_THRESHOLD_FALLBACK;
        let mut visit = |threshold: u32| -> bool {
            if is_threshold_reached(base, threshold) {
                return false;
            }
            let dist = threshold.wrapping_sub(base);
            if dist == 0 || dist >= 0x4000_0000 {
                return false;
            }
            if dist < best_dist {
                best_dist = dist;
                best_threshold = threshold;
            }
            true
        };
        for waiter in waiters {
            if !visit(waiter.handle.threshold) {
                return MIN_THRESHOLD_FALLBACK;
            }
        }
        if let Some(t) = extra {
            if !visit(t) {
                return MIN_THRESHOLD_FALLBACK;
            }
        }
        best_threshold
    }

    /// Returns the last run of increments. Has those that any value read before this
    /// was called is made up of.
    #[must_use]
    pub fn last_run(&self) -> IncrementRun {
        IncrementRun(self.last_run.load(Ordering::Acquire))
    }

    /// Returns the current syncpoint value.
    #[must_use]
    pub fn value(&self) -> u32 {
        self.value.0.load(Ordering::Acquire)
    }

    /// Whether `threshold` was reached.
    #[must_use]
    pub fn is_reached(&self, threshold: u32) -> bool {
        is_threshold_reached(self.value(), threshold)
    }

    /// Registers a callback that fires when `threshold` is reached.
    ///
    /// Returns a token for [`Self::unregister_callback`], or `None` if already
    /// past threshold (callback is called immediately).
    pub fn register_callback(
        &self,
        threshold: u32,
        callback: Arc<dyn Fn(Option<&SyncpointWaiterHandle>) + Send + Sync>,
    ) -> Option<u64> {
        let mut waiters = self.waiter_and_publish.0.waiters.lock();

        let base = self.value.0.load(Ordering::Acquire);
        if is_threshold_reached(base, threshold) {
            drop(waiters);
            callback(None);
            return None;
        }

        // Dekker pairing with `increment_and_publish`: publish both the
        // updated `min_waiter_threshold` (`SeqCst`) and `waiter_count += 1`
        // (`SeqCst`) BEFORE re-reading `value` (`SeqCst`). Any concurrent
        // increment that runs `value.fetch_add(1, SeqCst)` before loading
        // `waiter_count` and `min_waiter_threshold` (`SeqCst`) either observes
        // a conservative threshold that forces locking `self.waiters` (waiting
        // until we push) or its increment is observed by our `value.load(SeqCst)`
        // below.
        let new_min = Self::compute_min_threshold(&waiters, Some(threshold), base);
        self.waiter_and_publish
            .0
            .min_waiter_threshold
            .store(new_min, Ordering::SeqCst);
        self.waiter_and_publish
            .0
            .waiter_count
            .fetch_add(1, Ordering::SeqCst);
        if is_threshold_reached(self.value.0.load(Ordering::SeqCst), threshold) {
            let rollback_min =
                Self::compute_min_threshold(&waiters, None, self.value.0.load(Ordering::Acquire));
            self.waiter_and_publish
                .0
                .min_waiter_threshold
                .store(rollback_min, Ordering::SeqCst);
            self.waiter_and_publish
                .0
                .waiter_count
                .fetch_sub(1, Ordering::Release);
            drop(waiters);
            callback(None);
            return None;
        }

        let token = self
            .waiter_and_publish
            .0
            .next_token
            .fetch_add(1, Ordering::Relaxed);
        waiters.push(Waiter {
            token,
            handle: SyncpointWaiterHandle {
                threshold,
                callback,
            },
        });
        Some(token)
    }

    /// Removes the waiter registered with `token`. Does nothing if it fired or
    /// was removed already.
    pub fn unregister_callback(&self, token: u64) {
        let mut waiters = self.waiter_and_publish.0.waiters.lock();
        if let Some(index) = waiters.iter().position(|waiter| waiter.token == token) {
            waiters.swap_remove(index);
            let next_min =
                Self::compute_min_threshold(&waiters, None, self.value.0.load(Ordering::Acquire));
            self.waiter_and_publish
                .0
                .min_waiter_threshold
                .store(next_min, Ordering::SeqCst);
            self.waiter_and_publish
                .0
                .waiter_count
                .fetch_sub(1, Ordering::Release);
        }
    }

    /// Increments the syncpoint value and fires any expired waiters.
    ///
    /// Returns the new value.
    pub fn increment(&self) -> u32 {
        self.increment_and_publish(SyncpointOrigin::OTHER, |_| {})
    }

    /// [`Self::increment`] by `origin`, running `publish` after the value advanced but
    /// before any waiter gets to know about it.
    pub(super) fn increment_and_publish(
        &self,
        origin: SyncpointOrigin,
        publish: impl FnOnce(&Self),
    ) -> u32 {
        self.increment_and_publish_value(origin, |sp, _| publish(sp))
    }

    /// [`Self::increment`] by `origin`, passing `(self, current)` to `publish`
    /// after the value advanced and before any waiter is notified so
    /// single-writer increments publish directly via [`Self::publish_value_hint`]
    /// without acquiring `WaiterAndPublishState::publish_lock`.
    pub(super) fn increment_and_publish_value(
        &self,
        origin: SyncpointOrigin,
        publish: impl FnOnce(&Self, u32),
    ) -> u32 {
        // Ahead of the value, so that whoever sees that also sees who it is from.
        // Skip the RMW CAS completely on consecutive increments from the same
        // non-OTHER origin (`next == run`).
        let mut run = self.last_run.load(Ordering::Acquire);
        loop {
            let next = IncrementRun(run).followed_by(origin).0;
            if next == run {
                break;
            }
            match self.last_run.compare_exchange_weak(
                run,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => run = actual,
            }
        }
        let current = self.value.0.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        publish(self, current);

        // Dekker fast-path: `value.fetch_add(1, SeqCst)` precedes these loads.
        // Skip locking `self.waiters` completely when zero waiters are
        // registered OR when the earliest upcoming waiter threshold has not
        // yet been reached.
        if self
            .waiter_and_publish
            .0
            .waiter_count
            .load(Ordering::SeqCst)
            == 0
        {
            return current;
        }
        let min_threshold = self
            .waiter_and_publish
            .0
            .min_waiter_threshold
            .load(Ordering::SeqCst);
        if min_threshold != MIN_THRESHOLD_FALLBACK && !is_threshold_reached(current, min_threshold)
        {
            return current;
        }

        // Collect expired waiters outside the lock to avoid deadlocks, keeping
        // up to 4 inline on the stack (spilling extras into `overflow`) so the
        // common 1–4 waiter wakeup performs zero heap allocations.
        let mut inline_expired: [Option<Waiter>; 4] = [None, None, None, None];
        let mut inline_len = 0usize;
        let mut overflow_expired: Vec<Waiter> = Vec::new();
        {
            let mut waiters = self.waiter_and_publish.0.waiters.lock();
            let mut i = 0;
            while i < waiters.len() {
                if is_threshold_reached(current, waiters[i].handle.threshold) {
                    let waiter = waiters.swap_remove(i);
                    if inline_len < inline_expired.len() {
                        inline_expired[inline_len] = Some(waiter);
                        inline_len += 1;
                    } else {
                        overflow_expired.push(waiter);
                    }
                } else {
                    i += 1;
                }
            }
            let latest = self.value.0.load(Ordering::Acquire);
            let next_min = Self::compute_min_threshold(&waiters, None, latest);
            self.waiter_and_publish
                .0
                .min_waiter_threshold
                .store(next_min, Ordering::SeqCst);
            let total_expired = inline_len + overflow_expired.len();
            if total_expired != 0 {
                self.waiter_and_publish
                    .0
                    .waiter_count
                    .fetch_sub(total_expired, Ordering::Release);
            }
        }

        for waiter in inline_expired[..inline_len].iter().flatten() {
            (waiter.handle.callback)(Some(&waiter.handle));
        }
        for waiter in &overflow_expired {
            (waiter.handle.callback)(Some(&waiter.handle));
        }

        current
    }

    /// Passes the current value to `observer`, never going back to an older one
    /// even if several threads increment the syncpoint at once.
    #[cfg(test)]
    #[inline]
    pub(super) fn publish_value(&self, observer: impl FnOnce(u32)) {
        self.publish_value_hint(self.value(), observer);
    }

    /// Lock-free single-writer publish path for a known incremented value `hint`
    /// (falling back to [`Self::publish_value_slow`] only on multi-thread
    /// contention), preserving strict observer mutual exclusion and wrap-aware
    /// monotonicity.
    #[inline]
    pub(super) fn publish_value_hint(&self, hint: u32, observer: impl FnOnce(u32)) {
        let state = self
            .waiter_and_publish
            .0
            .publish_state
            .load(Ordering::Acquire);
        if (state & PUBLISH_ACTIVE_MASK) == 0 {
            if (state & PUBLISH_HAS_VALUE) != 0 && is_threshold_reached(state as u32, hint) {
                return;
            }
            if self
                .waiter_and_publish
                .0
                .publish_state
                .compare_exchange(
                    state,
                    state | PUBLISH_BUSY,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                let mut guard = PublishGuard {
                    state: &self.waiter_and_publish.0.publish_state,
                    rollback: state,
                    committed: false,
                };
                observer(hint);
                self.waiter_and_publish
                    .0
                    .publish_state
                    .store(PUBLISH_HAS_VALUE | u64::from(hint), Ordering::Release);
                guard.committed = true;
                return;
            }
        }
        self.publish_value_slow(false, observer);
    }

    /// Unconditionally passes the latest syncpoint value to `observer` under
    /// `WaiterAndPublishState::publish_lock` (used when installing a new SHM observer so it
    /// always receives the initial value even if unchanged).
    pub(super) fn publish_value_forced(&self, observer: impl FnOnce(u32)) {
        self.publish_value_slow(true, observer);
    }

    #[cold]
    #[inline(never)]
    fn publish_value_slow(&self, force: bool, observer: impl FnOnce(u32)) {
        let _lock = self.waiter_and_publish.0.publish_lock.lock();
        let prev_state = loop {
            let state = self
                .waiter_and_publish
                .0
                .publish_state
                .load(Ordering::Acquire);
            if (state & PUBLISH_BUSY) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if self
                .waiter_and_publish
                .0
                .publish_state
                .compare_exchange_weak(
                    state,
                    state | PUBLISH_LOCKED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                break state;
            }
        };
        let mut guard = PublishGuard {
            state: &self.waiter_and_publish.0.publish_state,
            rollback: prev_state,
            committed: false,
        };
        let current = self.value();
        let already_published = !force
            && (prev_state & PUBLISH_HAS_VALUE) != 0
            && is_threshold_reached(prev_state as u32, current);
        let next_state = if already_published {
            prev_state
        } else {
            observer(current);
            PUBLISH_HAS_VALUE | u64::from(current)
        };
        self.waiter_and_publish
            .0
            .publish_state
            .store(next_state, Ordering::Release);
        guard.committed = true;
    }

    /// Number of waiters that neither fired nor were unregistered.
    #[cfg(test)]
    fn waiter_count(&self) -> usize {
        self.waiter_and_publish.0.waiters.lock().len()
    }

    /// Sets the value without firing waiters.
    #[cfg(test)]
    pub(super) fn set_value(&self, value: u32) {
        self.value.0.store(value, Ordering::Release);
        self.waiter_and_publish
            .0
            .publish_state
            .store(0, Ordering::Release);
        self.waiter_and_publish
            .0
            .min_waiter_threshold
            .store(MIN_THRESHOLD_FALLBACK, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run only goes on for as long as nobody else increments the syncpoint.
    #[test]
    fn increments_by_others_start_a_new_run() {
        let (first, second) = (SyncpointOrigin::unique(), SyncpointOrigin::unique());
        assert_ne!(first, second);
        assert_ne!(first, SyncpointOrigin::OTHER);

        let syncpoint = Syncpoint::new(0);
        let increment = |origin| {
            syncpoint.increment_and_publish(origin, |_| {});
            syncpoint.last_run()
        };
        let run = increment(first);
        assert_eq!(run.origin(), first);
        assert_eq!(increment(first), run);

        // Even if they are followed by one that continues the first run.
        for other in [second, SyncpointOrigin::OTHER] {
            let run = syncpoint.last_run();
            assert_eq!(increment(other).origin(), other);
            assert_ne!(increment(first), run);
            assert_eq!(syncpoint.last_run().origin(), first);
        }
        // There is no telling others apart.
        assert_ne!(
            increment(SyncpointOrigin::OTHER),
            increment(SyncpointOrigin::OTHER)
        );
        assert_eq!(syncpoint.value(), 8);
    }

    fn counting(
        counter: &Arc<AtomicU32>,
    ) -> Arc<dyn Fn(Option<&SyncpointWaiterHandle>) + Send + Sync> {
        let counter = Arc::clone(counter);
        Arc::new(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
        })
    }

    #[test]
    fn tokens_stay_valid_while_other_waiters_come_and_go() {
        let syncpoint = Syncpoint::new(0);
        let fired: [Arc<AtomicU32>; 3] = std::array::from_fn(|_| Arc::default());

        syncpoint.register_callback(1, counting(&fired[0])).unwrap();
        let canceled = syncpoint.register_callback(2, counting(&fired[1])).unwrap();
        syncpoint.register_callback(2, counting(&fired[2])).unwrap();

        // Firing the first waiter moves the others around.
        syncpoint.increment();
        syncpoint.unregister_callback(canceled);
        assert_eq!(syncpoint.waiter_count(), 1, "canceled waiter is gone");
        syncpoint.unregister_callback(canceled);
        assert_eq!(syncpoint.waiter_count(), 1, "canceling again is a no-op");

        syncpoint.increment();
        assert_eq!(
            fired.each_ref().map(|f| f.load(Ordering::SeqCst)),
            [1, 0, 1]
        );
        assert_eq!(syncpoint.waiter_count(), 0);
    }

    #[test]
    fn thresholds_work_across_the_wrap_around() {
        let syncpoint = Syncpoint::new(0);
        syncpoint.set_value(0xFFFF_FFFE);
        assert!(syncpoint.is_reached(0xFFFF_FFFE));
        assert!(syncpoint.is_reached(0x9000_0000));
        assert!(!syncpoint.is_reached(0xFFFF_FFFF));

        let fired = Arc::<AtomicU32>::default();
        assert!(syncpoint.register_callback(1, counting(&fired)).is_some());
        assert_eq!(syncpoint.increment(), 0xFFFF_FFFF);
        assert_eq!(syncpoint.increment(), 0);
        assert_eq!(fired.load(Ordering::SeqCst), 0);
        assert_eq!(syncpoint.increment(), 1);
        assert_eq!(fired.load(Ordering::SeqCst), 1);
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .waiter_count
                .load(Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn waiter_count_dekker_fast_path_never_misses_concurrent_waiters() {
        use std::sync::Barrier;

        let syncpoint = Arc::new(Syncpoint::new(7));
        // Sequential increments with zero waiters hit the lock-free fast path.
        for expected in 1..=16u32 {
            assert_eq!(syncpoint.increment(), expected);
            assert_eq!(
                syncpoint
                    .waiter_and_publish
                    .0
                    .waiter_count
                    .load(Ordering::SeqCst),
                0
            );
        }

        // Concurrent register + increment stress across many rounds: every
        // threshold must fire exactly once (either immediately or on increment),
        // with zero lost wakeups and `waiter_count == 0` afterwards.
        const ROUNDS: u32 = 2000;
        let base = syncpoint.value();
        let fired = Arc::new(AtomicU32::new(0));
        let start = Arc::new(Barrier::new(2));

        let sp_inc = Arc::clone(&syncpoint);
        let start_inc = Arc::clone(&start);
        let inc_thread = std::thread::spawn(move || {
            start_inc.wait();
            for _ in 0..ROUNDS {
                sp_inc.increment();
            }
        });

        start.wait();
        for offset in 1..=ROUNDS {
            let _ = syncpoint.register_callback(base.wrapping_add(offset), counting(&fired));
        }
        inc_thread.join().expect("increment thread");

        assert_eq!(fired.load(Ordering::SeqCst), ROUNDS);
        assert_eq!(syncpoint.waiter_count(), 0);
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .waiter_count
                .load(Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn expired_waiters_fire_for_both_inline_and_overflow_batches() {
        let syncpoint = Syncpoint::new(9);
        let origin = SyncpointOrigin::unique();
        let fired = Arc::<AtomicU32>::default();

        // Register 7 waiters all expiring at threshold 2 (4 inline + 3 overflow)
        // plus 1 waiter at threshold 3 that must remain pending.
        for _ in 0..7 {
            assert!(syncpoint.register_callback(2, counting(&fired)).is_some());
        }
        assert!(syncpoint.register_callback(3, counting(&fired)).is_some());

        // First increment sets `last_run` to `origin`; second hits `next == run`.
        assert_eq!(syncpoint.increment_and_publish(origin, |_| {}), 1);
        assert_eq!(fired.load(Ordering::SeqCst), 0);
        let first_run = syncpoint.last_run();
        assert_eq!(syncpoint.increment_and_publish(origin, |_| {}), 2);
        assert_eq!(syncpoint.last_run(), first_run);
        assert_eq!(fired.load(Ordering::SeqCst), 7);
        assert_eq!(syncpoint.waiter_count(), 1);
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .waiter_count
                .load(Ordering::SeqCst),
            1
        );

        assert_eq!(syncpoint.increment_and_publish(origin, |_| {}), 3);
        assert_eq!(fired.load(Ordering::SeqCst), 8);
        assert_eq!(syncpoint.waiter_count(), 0);
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .waiter_count
                .load(Ordering::SeqCst),
            0
        );
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            MIN_THRESHOLD_FALLBACK
        );
    }

    #[test]
    fn min_waiter_threshold_skips_unreached_waiters_including_wrap_around() {
        let syncpoint = Syncpoint::new(12);
        let fired_far = Arc::<AtomicU32>::default();
        let fired_near = Arc::<AtomicU32>::default();

        // Register far threshold first, then earlier threshold: cached min tracks earliest.
        let tok_far = syncpoint
            .register_callback(10, counting(&fired_far))
            .unwrap();
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            10
        );
        let tok_near = syncpoint
            .register_callback(5, counting(&fired_near))
            .unwrap();
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            5
        );

        // Unregistering the earlier waiter promotes the cached min back to 10.
        syncpoint.unregister_callback(tok_near);
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            10
        );

        // Re-register threshold 4; increments 1..=3 hit the lock-free skip.
        assert!(
            syncpoint
                .register_callback(4, counting(&fired_near))
                .is_some()
        );
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            4
        );
        for expected in 1..=3u32 {
            assert_eq!(syncpoint.increment(), expected);
            assert_eq!(fired_near.load(Ordering::SeqCst), 0);
            assert_eq!(fired_far.load(Ordering::SeqCst), 0);
        }
        assert_eq!(syncpoint.increment(), 4);
        assert_eq!(fired_near.load(Ordering::SeqCst), 1);
        assert_eq!(fired_far.load(Ordering::SeqCst), 0);
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            10
        );

        syncpoint.unregister_callback(tok_far);
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            MIN_THRESHOLD_FALLBACK
        );

        // Wrap-around across `0xFFFF_FFFF -> 0 -> 1`:
        // Exact `u32::MAX` threshold falls back to `MIN_THRESHOLD_FALLBACK`,
        // then once fired, threshold `2` caches cleanly across `0 -> 1 -> 2`.
        syncpoint.set_value(0xFFFF_FFFE);
        let fired_max = Arc::<AtomicU32>::default();
        let fired_wrap = Arc::<AtomicU32>::default();
        assert!(
            syncpoint
                .register_callback(2, counting(&fired_wrap))
                .is_some()
        );
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            2
        );
        assert!(
            syncpoint
                .register_callback(u32::MAX, counting(&fired_max))
                .is_some()
        );
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            MIN_THRESHOLD_FALLBACK
        );

        assert_eq!(syncpoint.increment(), u32::MAX);
        assert_eq!(fired_max.load(Ordering::SeqCst), 1);
        assert_eq!(fired_wrap.load(Ordering::SeqCst), 0);
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            2
        );

        assert_eq!(syncpoint.increment(), 0);
        assert_eq!(syncpoint.increment(), 1);
        assert_eq!(fired_wrap.load(Ordering::SeqCst), 0);
        assert_eq!(syncpoint.increment(), 2);
        assert_eq!(fired_wrap.load(Ordering::SeqCst), 1);
        assert_eq!(
            syncpoint
                .waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            MIN_THRESHOLD_FALLBACK
        );
    }

    #[test]
    fn publish_value_lock_free_is_monotonic_under_concurrency_and_wrap() {
        // Wrap-around monotonicity: `0xFFFF_FFFE -> 0xFFFF_FFFF -> 0 -> 1`.
        let wrap_sp = Syncpoint::new(13);
        wrap_sp.set_value(0xFFFF_FFFE);
        let mut seen = Vec::new();
        for _ in 0..4 {
            wrap_sp.increment_and_publish(SyncpointOrigin::OTHER, |sp| {
                sp.publish_value(|v| seen.push(v));
            });
        }
        assert_eq!(seen, vec![0xFFFF_FFFF, 0, 1, 2]);

        // Multi-threaded concurrent publish + waiter stress: observer values
        // never decrease and final published value equals total increments.
        let sp = Arc::new(Syncpoint::new(14));
        let mirror = Arc::new(AtomicU32::new(0));
        let far_fired = Arc::<AtomicU32>::default();
        // Keep a live far waiter registered so `min_waiter_threshold` skip path
        // is exercised concurrently with monotonic publish.
        assert!(sp.register_callback(10_000, counting(&far_fired)).is_some());
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let sp = Arc::clone(&sp);
                let mirror = Arc::clone(&mirror);
                scope.spawn(move || {
                    for _ in 0..500 {
                        sp.increment_and_publish(SyncpointOrigin::OTHER, |s| {
                            s.publish_value(|v| {
                                let prev = mirror.swap(v, Ordering::SeqCst);
                                assert!(prev <= v, "published values must never go backwards");
                            });
                        });
                    }
                });
            }
        });
        assert_eq!(mirror.load(Ordering::SeqCst), 2000);
        assert_eq!(far_fired.load(Ordering::SeqCst), 0);
        assert_eq!(
            sp.waiter_and_publish
                .0
                .min_waiter_threshold
                .load(Ordering::SeqCst),
            10_000
        );

        // Uncontended single-writer `publish_value_hint` skips `publish_lock`
        // completely (even if `publish_lock` is held externally!), skips stale
        // hints, and forced publish always delivers the latest value.
        let lf = Syncpoint::new(15);
        lf.set_value(0xFFFF_FFFE);
        let mut out = Vec::new();
        {
            let _held = lf.waiter_and_publish.0.publish_lock.lock();
            for _ in 0..4 {
                lf.increment_and_publish_value(SyncpointOrigin::OTHER, |s, cur| {
                    s.publish_value_hint(cur, |v| out.push(v));
                });
            }
            // Stale hint (`0` when `2` is already published) is skipped lock-free.
            lf.publish_value_hint(0, |v| out.push(v));
        }
        assert_eq!(out, vec![0xFFFF_FFFF, 0, 1, 2]);

        let mut forced = None;
        lf.publish_value_forced(|v| forced = Some(v));
        assert_eq!(forced, Some(2));
    }

    #[test]
    fn value_is_cache_line_padded_separately_from_waiter_and_publish_state() {
        let value_off = core::mem::offset_of!(Syncpoint, value);
        let wp_off = core::mem::offset_of!(Syncpoint, waiter_and_publish);
        assert!(
            value_off.abs_diff(wp_off) >= 64,
            "value ({value_off}) and waiter_and_publish ({wp_off}) must occupy distinct 64-byte cache lines"
        );
        assert_eq!(core::mem::align_of::<Syncpoint>(), 64);

        // Increment with no observer callback leaves `publish_state` untouched (0).
        let sp = Syncpoint::new(16);
        assert_eq!(
            sp.increment_and_publish_value(SyncpointOrigin::OTHER, |_, _| {}),
            1
        );
        assert_eq!(
            sp.waiter_and_publish
                .0
                .publish_state
                .load(Ordering::Acquire),
            0
        );
    }
}
