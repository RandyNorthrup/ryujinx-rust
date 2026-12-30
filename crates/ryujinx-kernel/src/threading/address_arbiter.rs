// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Address arbiter and condition variables (M5.5). Mirrors the waiter-registry
//! core of C# `KAddressArbiter`/`KConditionVariable`.
//!
//! These back the futex-like SVCs (`svcWaitForAddress`/`svcSignalToAddress`) and
//! process-wide condition variables (`svcWaitProcessWideKeyAtomic`/
//! `svcSignalProcessWideKey`). A thread blocks on a guest *address*; signalling
//! wakes up to N waiters on that address, highest priority first.
//!
//! The kernel side -- the priority-ordered waiter registry and wake selection --
//! is implemented here. The atomic read/compare/modify of the guest value at the
//! address is the caller's side (the CPU/guest, wired in Phase 6); the wait
//! methods take the current value and report whether the caller must write back.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

use super::ThreadId;
use super::fast_collections::{FastIntMap, InlineWaiters};

/// Number of lock-free waiter-count hint buckets for `svcSignalToAddress`
/// (`Signal`) and `svcSignalProcessWideKey` idle fast paths.
pub const ARBITER_BUCKETS: usize = 4096;

/// Golden-ratio multiplier for Fibonacci hashing of guest arbiter addresses.
const ARBITER_BUCKET_FIB_MULT: u64 = 0x9E37_79B9_7F4A_7C15;
/// Right shift extracting the top `log2(ARBITER_BUCKETS)` bits of the 64-bit
/// Fibonacci product.
const ARBITER_BUCKET_SHIFT: u32 = u64::BITS - ARBITER_BUCKETS.trailing_zeros();

const _: () = assert!(ARBITER_BUCKETS.is_power_of_two());

/// Maps a guest arbiter address to its lock-free waiter-count bucket.
///
/// Uses Fibonacci hashing into `0..ARBITER_BUCKETS` so adjacent 4-/8-byte
/// guest futexes and condvars scatter across distinct 64-byte cache lines.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)] // Top 12 bits fit in `0..ARBITER_BUCKETS`.
pub const fn arbiter_bucket_index(address: u64) -> usize {
    (address.wrapping_mul(ARBITER_BUCKET_FIB_MULT) >> ARBITER_BUCKET_SHIFT) as usize
}

/// Allocates a zeroed `[AtomicU32; ARBITER_BUCKETS]` directly on the heap to
/// avoid placing 16 KiB temporary arrays on the stack.
fn new_bucket_array() -> Arc<[AtomicU32; ARBITER_BUCKETS]> {
    let boxed: Box<[AtomicU32; ARBITER_BUCKETS]> = (0..ARBITER_BUCKETS)
        .map(|_| AtomicU32::new(0))
        .collect::<Vec<_>>()
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("bucket count matches ARBITER_BUCKETS"));
    Arc::from(boxed)
}

/// One lock-free `svcSignalProcessWideKey` whose "no waiters" clear of the guest
/// condvar word is in flight, counted in the high half of a condvar bucket.
const CONDVAR_CLEAR_UNIT: u32 = 1 << 16;
/// Registered condvar waiters, counted in the low half of a condvar bucket.
const CONDVAR_WAITER_MASK: u32 = CONDVAR_CLEAR_UNIT - 1;
/// Busy-wait iterations before a registering waiter yields its host slice to an
/// in-flight clear.
const CONDVAR_CLEAR_SPINS: u32 = 64;

/// Completes `svcSignalProcessWideKey` without the kernel lock when no thread
/// waits in `address`'s bucket, returning `false` when the caller must take the
/// locked path.
///
/// Signaling an idle condition variable must also clear its guest word (that is
/// `clear_word`), and doing so outside the kernel lock could overwrite the `1` a
/// concurrent waiter just published: later signalers would then read `0`, skip
/// the SVC, and strand that waiter. Waiters and in-flight clears therefore share
/// one atomic, so its modification order settles every race:
///
/// - the clear is counted first: the waiter sees it and, before publishing its
///   word, waits for the clear to finish (`announce_condvar_waiter`);
/// - the waiter is counted first: the clear sees it here and backs off.
pub fn try_signal_idle_condvar(
    buckets: &[AtomicU32; ARBITER_BUCKETS],
    address: u64,
    clear_word: impl FnOnce(),
) -> bool {
    /// Retires the in-flight clear even if `clear_word` unwinds.
    struct InFlight<'a>(&'a AtomicU32);
    impl Drop for InFlight<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(CONDVAR_CLEAR_UNIT, Ordering::Release);
        }
    }

    let bucket = &buckets[arbiter_bucket_index(address)];
    if bucket.load(Ordering::Relaxed) & CONDVAR_WAITER_MASK != 0 {
        return false;
    }
    let previous = bucket.fetch_add(CONDVAR_CLEAR_UNIT, Ordering::SeqCst);
    let _in_flight = InFlight(bucket);
    if previous & CONDVAR_WAITER_MASK != 0 {
        return false;
    }
    clear_word();
    true
}

/// Counts a condvar waiter into `address`'s bucket and waits out any lock-free
/// clear already in flight there, so the condvar word published next cannot be
/// overwritten by [`try_signal_idle_condvar`].
pub(crate) fn announce_condvar_waiter_in_buckets(
    buckets: &[AtomicU32; ARBITER_BUCKETS],
    address: u64,
) {
    let bucket = &buckets[arbiter_bucket_index(address)];
    let mut state = bucket.fetch_add(1, Ordering::SeqCst);
    let mut spins = 0u32;
    while state >= CONDVAR_CLEAR_UNIT {
        if spins < CONDVAR_CLEAR_SPINS {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
        state = bucket.load(Ordering::Acquire);
    }
}

/// How `svcWaitForAddress` compares the guest value. Mirrors C#
/// `ArbitrationType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArbitrationType {
    /// Block if `*address < value`.
    WaitIfLessThan = 0,
    /// Block if `*address < value`, decrementing it.
    DecrementAndWaitIfLessThan = 1,
    /// Block if `*address == value`.
    WaitIfEqual = 2,
    /// Block if 64-bit `*address == value` (Horizon OS 19.0.0+).
    WaitIfEqual64 = 3,
}

#[derive(Debug, Clone, Copy, Default)]
struct Waiter {
    thread: ThreadId,
    priority: usize,
}

/// Tracks threads blocked on guest addresses (arbiter and condvar waits).
///
/// Wakes threads in priority order with O(1) per-address bucket lookup and
/// zero-allocation inline waiter buffers (`<= 4` waiters).
#[derive(Debug)]
pub struct KAddressArbiter {
    arbiter_waiters: FastIntMap<u64, InlineWaiters<Waiter>>,
    arbiter_by_thread: FastIntMap<ThreadId, u64>,
    arbiter_bucket_counts: Arc<[AtomicU32; ARBITER_BUCKETS]>,
    condvar_waiters: FastIntMap<u64, InlineWaiters<Waiter>>,
    condvar_by_thread: FastIntMap<ThreadId, u64>,
    condvar_bucket_counts: Arc<[AtomicU32; ARBITER_BUCKETS]>,
}

impl Default for KAddressArbiter {
    fn default() -> Self {
        Self {
            arbiter_waiters: FastIntMap::default(),
            arbiter_by_thread: FastIntMap::default(),
            arbiter_bucket_counts: new_bucket_array(),
            condvar_waiters: FastIntMap::default(),
            condvar_by_thread: FastIntMap::default(),
            condvar_bucket_counts: new_bucket_array(),
        }
    }
}

impl Clone for KAddressArbiter {
    fn clone(&self) -> Self {
        let counts = new_bucket_array();
        for i in 0..ARBITER_BUCKETS {
            counts[i].store(
                self.arbiter_bucket_counts[i].load(Ordering::Relaxed),
                Ordering::Relaxed,
            );
        }
        // In-flight clears belong to the original's signalers, not the copy's.
        let condvar_counts = new_bucket_array();
        for i in 0..ARBITER_BUCKETS {
            condvar_counts[i].store(
                self.condvar_bucket_counts[i].load(Ordering::Relaxed) & CONDVAR_WAITER_MASK,
                Ordering::Relaxed,
            );
        }
        Self {
            arbiter_waiters: self.arbiter_waiters.clone(),
            arbiter_by_thread: self.arbiter_by_thread.clone(),
            arbiter_bucket_counts: counts,
            condvar_waiters: self.condvar_waiters.clone(),
            condvar_by_thread: self.condvar_by_thread.clone(),
            condvar_bucket_counts: condvar_counts,
        }
    }
}

/// Wakes up to `count` highest-priority waiters on `address` (`count <= 0`
/// wakes all, matching Horizon OS / C# `KAddressArbiter`), invoking `on_wake`
/// for each woken thread in priority order (FIFO within a priority) with zero
/// heap allocations for `<= 4` waiters.
fn wake_each(
    buckets: &mut FastIntMap<u64, InlineWaiters<Waiter>>,
    by_thread: &mut FastIntMap<ThreadId, u64>,
    address: u64,
    count: i32,
    mut on_wake: impl FnMut(ThreadId),
) {
    let Some(queue) = buckets.get_mut(&address) else {
        return;
    };
    if queue.is_empty() {
        buckets.remove(&address);
        return;
    }
    if count == 1 {
        // Fast path (99% of Switch futex/condvar wakes): single waiter, zero allocs.
        let mut best_idx = 0usize;
        let mut best_prio = queue.get(0).priority;
        for (i, w) in queue.iter().enumerate().skip(1) {
            if w.priority < best_prio {
                best_prio = w.priority;
                best_idx = i;
            }
        }
        let woken = queue.remove(best_idx).thread;
        by_thread.remove(&woken);
        if queue.is_empty() {
            buckets.remove(&address);
        }
        on_wake(woken);
        return;
    }
    let take = if count <= 0 {
        queue.len()
    } else {
        usize::try_from(count).unwrap_or(0).min(queue.len())
    };
    if take == 0 {
        return;
    }
    if take == queue.len() {
        let mut drained = buckets.remove(&address).unwrap_or_default();
        drained.drain_sorted_by_key(
            |w| w.priority,
            |w| {
                by_thread.remove(&w.thread);
                on_wake(w.thread);
            },
        );
        return;
    }
    for _ in 0..take {
        let mut best_idx = 0usize;
        let mut best_prio = queue.get(0).priority;
        for (i, w) in queue.iter().enumerate().skip(1) {
            if w.priority < best_prio {
                best_prio = w.priority;
                best_idx = i;
            }
        }
        let woken = queue.remove(best_idx).thread;
        by_thread.remove(&woken);
        on_wake(woken);
    }
    if queue.is_empty() {
        buckets.remove(&address);
    }
}

fn remove_by_thread(
    buckets: &mut FastIntMap<u64, InlineWaiters<Waiter>>,
    by_thread: &mut FastIntMap<ThreadId, u64>,
    thread: ThreadId,
) -> bool {
    let Some(address) = by_thread.remove(&thread) else {
        return false;
    };
    if let Some(queue) = buckets.get_mut(&address) {
        let before = queue.len();
        queue.retain(|w| w.thread != thread);
        let removed = queue.len() != before;
        if queue.is_empty() {
            buckets.remove(&address);
        }
        return removed;
    }
    false
}

impl KAddressArbiter {
    /// Creates an empty arbiter.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attempts to block `thread` on `address` per `kind`, given the
    /// `current_value` read from the guest. Returns `Ok(should_decrement)` if the
    /// thread was registered (`should_decrement` true only for
    /// `DecrementAndWaitIfLessThan`).
    ///
    /// # Errors
    ///
    /// Returns [`kernel_result::INVALID_STATE`] when the comparison condition is
    /// not satisfied (the thread should not block).
    pub fn wait_for_address(
        &mut self,
        address: u64,
        kind: ArbitrationType,
        value: i32,
        current_value: i32,
        thread: ThreadId,
        priority: usize,
    ) -> Result<bool, ResultCode> {
        let (condition, decrement) = match kind {
            ArbitrationType::WaitIfLessThan => (current_value < value, false),
            ArbitrationType::DecrementAndWaitIfLessThan => {
                (current_value < value, current_value < value)
            }
            ArbitrationType::WaitIfEqual | ArbitrationType::WaitIfEqual64 => {
                (current_value == value, false)
            }
        };
        if !condition {
            return Err(kernel_result::INVALID_STATE);
        }
        self.register_arbiter_waiter(address, thread, priority);
        Ok(decrement)
    }

    /// Shared atomic waiter-count buckets (`ARBITER_BUCKETS`) indexed by
    /// [`arbiter_bucket_index`] for lock-free Dekker-safe `svcSignalToAddress`
    /// (`Signal`) fast paths when zero waiters exist on an address.
    #[must_use]
    pub fn arbiter_bucket_counts(&self) -> Arc<[AtomicU32; ARBITER_BUCKETS]> {
        Arc::clone(&self.arbiter_bucket_counts)
    }

    /// Dekker-protocol wait-check entry: atomically increments the waiter count
    /// for `address`'s bucket with `SeqCst` ordering and issues a `SeqCst` fence
    /// BEFORE reading guest memory in `svcWaitForAddress`, guaranteeing a
    /// concurrent lock-free `svcSignalToAddress(Signal)` cannot miss this waiter.
    #[inline]
    #[must_use]
    pub fn begin_arbiter_wait_check(&self, address: u64) -> usize {
        let bucket = arbiter_bucket_index(address);
        self.arbiter_bucket_counts[bucket].fetch_add(1, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        bucket
    }

    /// Cancels a [`Self::begin_arbiter_wait_check`] reservation when the guest
    /// wait predicate failed or `timeout == 0` prevented blocking.
    #[inline]
    pub fn cancel_arbiter_wait_check(&self, bucket: usize) {
        self.arbiter_bucket_counts[bucket].fetch_sub(1, Ordering::Release);
    }

    /// Register `thread` as an arbiter waiter on `address` after the SVC handler
    /// has verified the comparison condition (and applied any conditional
    /// decrement) against guest memory.
    pub fn register_arbiter_waiter(&mut self, address: u64, thread: ThreadId, priority: usize) {
        let bucket = arbiter_bucket_index(address);
        self.arbiter_bucket_counts[bucket].fetch_add(1, Ordering::SeqCst);
        self.register_arbiter_waiter_precounted(address, thread, priority);
    }

    /// Register `thread` as an arbiter waiter whose bucket counter was already
    /// incremented via [`Self::begin_arbiter_wait_check`].
    pub fn register_arbiter_waiter_precounted(
        &mut self,
        address: u64,
        thread: ThreadId,
        priority: usize,
    ) {
        self.arbiter_waiters
            .entry(address)
            .or_default()
            .push(Waiter { thread, priority });
        self.arbiter_by_thread.insert(thread, address);
    }

    /// Remove `thread` from the arbiter waiter list (whatever address it waits
    /// on), returning whether it was present. Used when a `svcWaitForAddress`
    /// times out before a `svcSignalToAddress` wakes it.
    pub fn remove_arbiter_waiter(&mut self, thread: ThreadId) -> bool {
        let Some(&address) = self.arbiter_by_thread.get(&thread) else {
            return false;
        };
        let removed = remove_by_thread(
            &mut self.arbiter_waiters,
            &mut self.arbiter_by_thread,
            thread,
        );
        if removed {
            self.arbiter_bucket_counts[arbiter_bucket_index(address)]
                .fetch_sub(1, Ordering::Release);
        }
        removed
    }

    /// Wakes up to `count` waiters on an arbiter `address` (`count <= 0` = all),
    /// invoking `on_wake` for each woken thread without allocating a `Vec`.
    pub fn signal_each(&mut self, address: u64, count: i32, mut on_wake: impl FnMut(ThreadId)) {
        let mut woken_count = 0u32;
        wake_each(
            &mut self.arbiter_waiters,
            &mut self.arbiter_by_thread,
            address,
            count,
            |tid| {
                woken_count += 1;
                on_wake(tid);
            },
        );
        if woken_count > 0 {
            self.arbiter_bucket_counts[arbiter_bucket_index(address)]
                .fetch_sub(woken_count, Ordering::Release);
        }
    }

    /// Wakes up to `count` waiters on an arbiter `address` (`count <= 0` = all).
    pub fn signal(&mut self, address: u64, count: i32) -> Vec<ThreadId> {
        let mut woken = Vec::new();
        self.signal_each(address, count, |tid| woken.push(tid));
        woken
    }

    /// Number of threads waiting on an arbiter `address`.
    #[must_use]
    pub fn arbiter_waiter_count(&self, address: u64) -> usize {
        self.arbiter_waiters
            .get(&address)
            .map_or(0, InlineWaiters::len)
    }

    /// The arbiter address `thread` is waiting on, if any (diagnostics).
    #[must_use]
    pub fn arbiter_wait_address(&self, thread: ThreadId) -> Option<u64> {
        self.arbiter_by_thread.get(&thread).copied()
    }

    /// The condition-variable address `thread` is waiting on, if any (diagnostics).
    #[must_use]
    pub fn condvar_wait_address(&self, thread: ThreadId) -> Option<u64> {
        self.condvar_by_thread.get(&thread).copied()
    }

    /// Shared condition-variable buckets indexed by [`arbiter_bucket_index`],
    /// consumed by [`try_signal_idle_condvar`].
    #[must_use]
    pub fn condvar_bucket_counts(&self) -> Arc<[AtomicU32; ARBITER_BUCKETS]> {
        Arc::clone(&self.condvar_bucket_counts)
    }

    /// Counts a condvar waiter into `address`'s bucket and waits out any
    /// lock-free clear already in flight there, so the condvar word the caller
    /// publishes next cannot be overwritten. A clear is a handful of
    /// instructions; signalers arriving later see the count and back off.
    fn announce_condvar_waiter(&self, address: u64) {
        announce_condvar_waiter_in_buckets(&self.condvar_bucket_counts, address);
    }

    /// Blocks `thread` on a condition-variable `address`
    /// (`svcWaitProcessWideKeyAtomic`).
    pub fn wait_condvar(&mut self, address: u64, thread: ThreadId, priority: usize) {
        self.announce_condvar_waiter(address);
        self.condvar_waiters
            .entry(address)
            .or_default()
            .push(Waiter { thread, priority });
        self.condvar_by_thread.insert(thread, address);
    }

    /// Wakes up to `count` waiters on a condition-variable `address`
    /// (`svcSignalProcessWideKey`; `count <= 0` = all), invoking `on_wake` for
    /// each woken thread without allocating a `Vec`.
    pub fn signal_condvar_each(
        &mut self,
        address: u64,
        count: i32,
        mut on_wake: impl FnMut(ThreadId),
    ) {
        let mut woken_count = 0u32;
        wake_each(
            &mut self.condvar_waiters,
            &mut self.condvar_by_thread,
            address,
            count,
            |tid| {
                woken_count += 1;
                on_wake(tid);
            },
        );
        if woken_count > 0 {
            self.condvar_bucket_counts[arbiter_bucket_index(address)]
                .fetch_sub(woken_count, Ordering::Release);
        }
    }

    /// Wakes up to `count` waiters on a condition-variable `address`
    /// (`svcSignalProcessWideKey`; `count <= 0` = all).
    pub fn signal_condvar(&mut self, address: u64, count: i32) -> Vec<ThreadId> {
        let mut woken = Vec::new();
        self.signal_condvar_each(address, count, |tid| woken.push(tid));
        woken
    }

    /// Number of threads waiting on a condition-variable `address`.
    #[must_use]
    pub fn condvar_waiter_count(&self, address: u64) -> usize {
        self.condvar_waiters
            .get(&address)
            .map_or(0, InlineWaiters::len)
    }

    /// Remove `thread` from the condition-variable waiter list (whatever address
    /// it waits on), returning whether it was present. Used when a wait times out
    /// before a `signal_condvar` wakes it, so a later signal does not double-wake
    /// it.
    pub fn remove_condvar_waiter(&mut self, thread: ThreadId) -> bool {
        let Some(&address) = self.condvar_by_thread.get(&thread) else {
            return false;
        };
        let removed = remove_by_thread(
            &mut self.condvar_waiters,
            &mut self.condvar_by_thread,
            thread,
        );
        if removed {
            self.condvar_bucket_counts[arbiter_bucket_index(address)]
                .fetch_sub(1, Ordering::Release);
        }
        removed
    }
}

#[cfg(test)]
mod tests {
    use super::{ArbitrationType, KAddressArbiter};

    #[test]
    fn wait_if_equal_blocks_only_when_equal() {
        let mut arb = KAddressArbiter::new();
        // *address == value -> blocks.
        assert_eq!(
            arb.wait_for_address(0x1000, ArbitrationType::WaitIfEqual, 5, 5, 1, 40),
            Ok(false)
        );
        assert_eq!(arb.arbiter_waiter_count(0x1000), 1);
        // *address != value -> does not block.
        assert!(
            arb.wait_for_address(0x1000, ArbitrationType::WaitIfEqual, 5, 9, 2, 40)
                .is_err()
        );
        assert_eq!(arb.arbiter_waiter_count(0x1000), 1);
    }

    #[test]
    fn decrement_variant_reports_writeback() {
        let mut arb = KAddressArbiter::new();
        assert_eq!(
            arb.wait_for_address(
                0x2000,
                ArbitrationType::DecrementAndWaitIfLessThan,
                3,
                1,
                7,
                30
            ),
            Ok(true) // caller must write current_value - 1 back to guest memory
        );
        assert!(
            arb.wait_for_address(0x2000, ArbitrationType::WaitIfLessThan, 3, 5, 8, 30)
                .is_err()
        ); // 5 < 3 is false
    }

    #[test]
    fn signal_wakes_highest_priority_first() {
        let mut arb = KAddressArbiter::new();
        arb.wait_for_address(0x3000, ArbitrationType::WaitIfEqual, 0, 0, 100, 40)
            .unwrap();
        arb.wait_for_address(0x3000, ArbitrationType::WaitIfEqual, 0, 0, 200, 10)
            .unwrap(); // higher
        arb.wait_for_address(0x3000, ArbitrationType::WaitIfEqual, 0, 0, 300, 25)
            .unwrap();

        // Wake 2: priorities 10 then 25 (lower number = higher priority).
        assert_eq!(arb.signal(0x3000, 2), vec![200, 300]);
        assert_eq!(arb.arbiter_waiter_count(0x3000), 1);
        assert_eq!(arb.signal(0x3000, -1), vec![100]); // wake all remaining
    }

    #[test]
    fn signal_zero_count_wakes_all_waiters() {
        let mut arb = KAddressArbiter::new();
        arb.wait_for_address(0x3000, ArbitrationType::WaitIfEqual, 0, 0, 10, 40)
            .unwrap();
        arb.wait_for_address(0x3000, ArbitrationType::WaitIfEqual, 0, 0, 20, 20)
            .unwrap();
        // Horizon OS / C# `KAddressArbiter`: `count <= 0` (including 0) wakes all.
        assert_eq!(arb.signal(0x3000, 0), vec![20, 10]);
        assert_eq!(arb.arbiter_waiter_count(0x3000), 0);

        arb.wait_condvar(0x4000, 1, 40);
        arb.wait_condvar(0x4000, 2, 20);
        assert_eq!(arb.signal_condvar(0x4000, 0), vec![2, 1]);
        assert_eq!(arb.condvar_waiter_count(0x4000), 0);
    }

    #[test]
    fn condvar_wait_and_signal() {
        let mut arb = KAddressArbiter::new();
        arb.wait_condvar(0x4000, 1, 40);
        arb.wait_condvar(0x4000, 2, 20);
        assert_eq!(arb.condvar_waiter_count(0x4000), 2);
        // Signal one: the higher-priority (20) waiter wakes first.
        assert_eq!(arb.signal_condvar(0x4000, 1), vec![2]);
        assert_eq!(arb.condvar_waiter_count(0x4000), 1);
    }

    #[test]
    fn bucketed_multi_address_fifo_and_removal() {
        let mut arb = KAddressArbiter::new();
        arb.register_arbiter_waiter(0x5000, 10, 30);
        arb.register_arbiter_waiter(0x5000, 11, 30);
        arb.register_arbiter_waiter(0x5000, 12, 20);
        arb.register_arbiter_waiter(0x6000, 20, 10);
        assert_eq!(arb.arbiter_wait_address(11), Some(0x5000));
        assert_eq!(arb.arbiter_wait_address(20), Some(0x6000));
        // Count=1 fast path wakes highest priority first, preserving FIFO on ties.
        assert_eq!(arb.signal(0x5000, 1), vec![12]);
        assert_eq!(arb.arbiter_wait_address(12), None);
        // Removing waiter 10 leaves 11 intact; address 0x6000 untouched.
        assert!(arb.remove_arbiter_waiter(10));
        assert!(!arb.remove_arbiter_waiter(10));
        assert_eq!(arb.arbiter_waiter_count(0x5000), 1);
        assert_eq!(arb.arbiter_waiter_count(0x6000), 1);
        assert_eq!(arb.signal(0x5000, 1), vec![11]);
        assert_eq!(arb.arbiter_waiter_count(0x5000), 0);
        assert_eq!(arb.signal(0x6000, -1), vec![20]);
    }

    #[test]
    fn atomic_bucket_counts_track_register_cancel_remove_and_signal() {
        use super::arbiter_bucket_index;
        use std::sync::atomic::Ordering;

        let mut arb = KAddressArbiter::new();
        let buckets = arb.arbiter_bucket_counts();
        let b1 = arbiter_bucket_index(0x5000);
        assert_eq!(buckets[b1].load(Ordering::SeqCst), 0);

        // Cancelled wait check leaves bucket at zero.
        let tok = arb.begin_arbiter_wait_check(0x5000);
        assert_eq!(buckets[b1].load(Ordering::SeqCst), 1);
        arb.cancel_arbiter_wait_check(tok);
        assert_eq!(buckets[b1].load(Ordering::SeqCst), 0);

        // Precounted registration + normal registration + timeout removal + signal drain.
        let tok2 = arb.begin_arbiter_wait_check(0x5000);
        arb.register_arbiter_waiter_precounted(0x5000, 1, 30);
        arb.register_arbiter_waiter(0x5000, 2, 20);
        assert_eq!(tok2, b1);
        assert_eq!(buckets[b1].load(Ordering::SeqCst), 2);
        assert!(arb.remove_arbiter_waiter(1));
        assert_eq!(buckets[b1].load(Ordering::SeqCst), 1);
        assert_eq!(arb.signal(0x5000, 1), vec![2]);
        assert_eq!(buckets[b1].load(Ordering::SeqCst), 0);
    }

    #[test]
    fn condvar_buckets_gate_the_lock_free_signal() {
        use super::{arbiter_bucket_index, try_signal_idle_condvar};
        use std::sync::atomic::Ordering;

        let mut arb = KAddressArbiter::new();
        let buckets = arb.condvar_bucket_counts();
        let bucket = arbiter_bucket_index(0x4000);

        // Idle: the signal completes lock-free and clears the guest word.
        let mut cleared = false;
        assert!(try_signal_idle_condvar(&buckets, 0x4000, || cleared = true));
        assert!(cleared);
        assert_eq!(buckets[bucket].load(Ordering::SeqCst), 0);

        // The count stays exact however a waiter leaves, and the word is never
        // cleared while one is registered.
        arb.wait_condvar(0x4000, 1, 40);
        arb.wait_condvar(0x4000, 2, 20);
        assert_eq!(buckets[bucket].load(Ordering::SeqCst), 2);
        let mut cleared = false;
        assert!(!try_signal_idle_condvar(&buckets, 0x4000, || cleared = true));
        assert!(!cleared);
        assert_eq!(buckets[bucket].load(Ordering::SeqCst), 2);
        assert_eq!(arb.signal_condvar(0x4000, 1), vec![2]);
        assert_eq!(buckets[bucket].load(Ordering::SeqCst), 1);
        assert!(arb.remove_condvar_waiter(1));
        assert!(!arb.remove_condvar_waiter(1));
        assert_eq!(buckets[bucket].load(Ordering::SeqCst), 0);
    }

    /// A waiter publishes `1` while lock-free signalers clear to `0`: for as
    /// long as the waiter is registered the word must read `1`, or a later
    /// signaler would skip the SVC and strand it.
    #[test]
    fn lock_free_clear_never_erases_a_registered_waiters_word() {
        use super::try_signal_idle_condvar;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

        const ADDRESS: u64 = 0x4000;
        let mut arb = KAddressArbiter::new();
        let word = Arc::new(AtomicU32::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let signalers: Vec<_> = (0..3)
            .map(|_| {
                let buckets = arb.condvar_bucket_counts();
                let word = Arc::clone(&word);
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        let _ = try_signal_idle_condvar(&buckets, ADDRESS, || {
                            word.store(0, Ordering::Release);
                        });
                    }
                })
            })
            .collect();
        for _ in 0..20_000 {
            arb.wait_condvar(ADDRESS, 1, 40);
            word.store(1, Ordering::Release);
            for _ in 0..8 {
                assert_eq!(word.load(Ordering::Acquire), 1);
                std::hint::spin_loop();
            }
            assert_eq!(arb.signal_condvar(ADDRESS, 1), vec![1]);
        }
        stop.store(true, Ordering::Relaxed);
        for signaler in signalers {
            signaler.join().expect("signaler");
        }
    }

    #[test]
    fn fibonacci_bucket_hash_scatters_adjacent_addresses_across_cache_lines() {
        use super::{ARBITER_BUCKETS, arbiter_bucket_index};
        use std::collections::HashSet;

        for addr in [0u64, 4, 8, 0x1000, 0x1004, 0x7FFF_FFFF_FFFC, u64::MAX] {
            assert!(arbiter_bucket_index(addr) < ARBITER_BUCKETS);
        }

        // 16 `AtomicU32` buckets occupy one 64-byte cache line (`bucket / 16`).
        // Adjacent 4-, 8-, 64-, and 4096-byte guest sync words must scatter
        // across 16 distinct cache lines to eliminate false sharing.
        for stride in [4u64, 8, 64, 4096] {
            let lines: HashSet<usize> = (0..16u64)
                .map(|i| arbiter_bucket_index(0x1000 + stride * i) / 16)
                .collect();
            assert_eq!(
                lines.len(),
                16,
                "stride {stride} should scatter 16 adjacent addresses across 16 cache lines"
            );
        }
    }
}
