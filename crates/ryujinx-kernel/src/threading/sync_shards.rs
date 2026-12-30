// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 64-shard address-keyed synchronization table for userspace sync SVCs.
//!
//! Covers `svcArbitrateLock` (`0x1A`), `svcArbitrateUnlock` (`0x1B`),
//! `svcWaitProcessWideKeyAtomic` (`0x1C`), `svcSignalProcessWideKey` (`0x1D`),
//! `svcWaitForAddress` (`0x34`), and `svcSignalToAddress` (`0x35`).
//!
//! # Concurrency & Lock Ordering
//!
//! Every operation obeys the strict global partial order:
//!
//! 1. `SyncShard[lo]` -> `SyncShard[hi]` (strictly ascending shard index when
//!    locking two shards for `0x1C`; single shard for `0x1A`, `0x1B`, `0x1D`,
//!    `0x34`, `0x35`, and timeout).
//! 2. `KernelContext` (scheduler / thread table lock), acquired via
//!    [`KernelSyncHooks::with_kernel`] ONLY when blocking, waking, or updating
//!    priority inheritance.
//! 3. `ThreadSyncSlot::held_mutex_waiters` (per-thread leaf lock; never
//!    acquires any other lock, and at most one thread's leaf lock is held at a
//!    time).
//!
//! No path holding `KernelContext` ever acquires a `SyncShard`, making lock
//! inversion impossible by construction.
//!
//! Contended mutex blocks (`0x1A`) and `0x1D` held-mutex PI boosts hold their
//! owning shard guard across `hooks.with_kernel(...)` so `0x1A` blocks `tid`
//! and evaluates authoritative `KernelContext` priorities atomically under the
//! shard — closing the priority-inversion windows where a concurrent
//! `svcSetThreadPriority` or transitive PI could observe `tid.is_runnable() ==
//! true` or stale mirrored priorities, and preventing concurrent `0x1B`
//! unlocks from observing an unboosted owner before PI finishes. `0x1C`
//! (`condvar_wait`) and `0x34` (`arbiter_wait`) drop their `SyncShard`
//! guard(s) BEFORE calling `hooks.with_kernel(...)`, guarding the window with
//! `wait_gen` and `pending_wake_result` so concurrent `0x1D`/`0x35` wakes
//! never convoy behind the global kernel lock while racing wakes and timeouts
//! are preserved race-free. Pure wake handoffs (`0x1B`, `0x1D` free-mutex
//! wakes, `0x35`, and sharded timeouts) record `pending_wake_result` and
//! advance the woken waiter's monotonic `wake_gen` while still holding the
//! shard, then drop that shard BEFORE calling `hooks.with_kernel(...)`.
//!
//! # Ticket-Safe `0x1D` Held-Mutex Scheduler Bypass
//!
//! When `svcSignalProcessWideKey` (`0x1D`) pops a waiter from a condition
//! variable whose associated mutex is currently held and the waiter's priority
//! does not require boosting the mutex owner (`waiter_prio >= owner_prio`), the
//! waiter is transferred to the mutex shard under a `WAIT_STATE_TRANSIT` guard
//! without ever acquiring `KernelContext`. Concurrent `KTimeManager` timeouts
//! observe `WAIT_STATE_TRANSIT` without holding any lock, wait a few cycles for
//! the transition to settle, and then re-read the settled `(wait_state,
//! wait_addr)` under the owning shard lock — preventing both lost wakeups and
//! double-wakes.

#![allow(clippy::significant_drop_tightening)]

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::{Mutex, MutexGuard};

use super::address_arbiter::{
    ARBITER_BUCKETS, announce_condvar_waiter_in_buckets, arbiter_bucket_index,
};
use super::fast_collections::{FastIntMap, InlineWaiters};
use super::{PRIORITIES_COUNT, ThreadId};
use crate::kernel::{GuestContext, KernelContext, MUTEX_HAS_LISTENERS_MASK};
use crate::threading::wait_result::WaitKind;

/// Number of cache-line-aligned synchronization shards (`0x1A..0x1D`).
pub const SYNC_SHARDS: usize = 64;

/// Maximum Horizon handle table slots (`KHandleTable::MAX_SIZE`).
const HANDLE_TABLE_SLOTS: usize = 1024;

/// Per-chunk thread-slot table sizing (`1024 * 256 = 262,144` O(1) fast slots,
/// backed by a lock-free 4-level radix tree for any higher [`ThreadId`]).
const SLOT_CHUNK_SIZE: usize = 256;
const SLOT_CHUNKS: usize = 1024;
const SLOT_RADIX: usize = 256;

/// Busy-wait iterations before a timeout or retirement observing
/// `WAIT_STATE_TRANSIT` yields its host slice to the in-flight `0x1D` handoff.
const WAIT_TRANSIT_SPINS: u32 = 64;

/// Nanosecond threshold (`2^60` ns, ~36.5 years) at or above which positive
/// guest wait timeouts (e.g. `i64::MAX` sentinels) are effectively infinite and
/// skip `KTimeManager` timer scheduling (matching `exec.rs`).
const SENTINEL_INFINITE_TIMEOUT_NS: i64 = 1i64 << 60;

/// Lock-free 1-slot inline `HeldWaiter` control bits (`ThreadSyncSlot::inline_ctrl`):
/// - bit 0: writer is currently populating or clearing the inline slot.
/// - bit 1: `inline_addr` / `inline_tid` hold a valid published `HeldWaiter`.
/// - bits 2..32: monotonic seqlock generation bumped on every write/removal.
const INLINE_BUSY_BIT: u32 = 1 << 0;
const INLINE_FULL_BIT: u32 = 1 << 1;
const INLINE_STATE_MASK: u32 = INLINE_BUSY_BIT | INLINE_FULL_BIT;
const INLINE_SEQ_STEP: u32 = 1 << 2;

#[inline]
fn pause_for_transit(spins: &mut u32) {
    if *spins < WAIT_TRANSIT_SPINS {
        *spins += 1;
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

/// Thread is not waiting in any [`SyncTable`] shard.
pub const WAIT_STATE_NONE: u8 = 0;
/// Thread is blocked in `svcArbitrateLock` (`0x1A`) on a mutex shard.
pub const WAIT_STATE_MUTEX: u8 = 1;
/// Thread is blocked in `svcWaitProcessWideKeyAtomic` (`0x1C`) on a condvar shard.
pub const WAIT_STATE_CONDVAR: u8 = 2;
/// Thread was moved from a condvar shard onto a held mutex shard by `0x1D`.
pub const WAIT_STATE_CONDVAR_MUTEX: u8 = 3;
/// Brief lock-free handoff state while `0x1D` moves a popped waiter from its
/// condvar shard to its mutex shard.
pub const WAIT_STATE_TRANSIT: u8 = 4;
/// Thread is blocked in `svcWaitForAddress` (`0x34`) on an arbiter shard.
pub const WAIT_STATE_ARBITER: u8 = 5;

/// Maps a 4-byte-aligned guest synchronization address to its shard index in
/// `0..SYNC_SHARDS`.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn sync_shard_index(address: u64) -> usize {
    (((address >> 2) ^ (address >> 8) ^ (address >> 14)) as usize) & (SYNC_SHARDS - 1)
}

/// Callback hook for sharded `0x1A..0x1D` scheduler and PI operations.
///
/// Invoked by [`SyncTable`] only when an operation needs [`KernelContext`]
/// access (strict lock order: `SyncShard[lo] -> SyncShard[hi] ->
/// KernelContext`).
pub trait KernelSyncHooks {
    /// Execute `f` with exclusive access to [`KernelContext`].
    fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext));
}

/// Parameters for [`SyncTable::condvar_wait`] (`svcWaitProcessWideKeyAtomic`).
#[derive(Debug, Clone, Copy)]
pub struct CondVarWaitRequest {
    /// Guest address of the mutex lock word to release.
    pub mutex: u64,
    /// Guest address of the condition variable word.
    pub cond_var: u64,
    /// Calling thread's userspace mutex tag (`X2`).
    pub tag: u32,
    /// Timeout in nanoseconds (`0` = immediate timeout, `< 0` = infinite, `> 0` = timed).
    pub timeout: i64,
}

/// Result of a sharded `svcWaitProcessWideKeyAtomic` (`0x1C`) call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CondVarWaitOutcome {
    /// Raw Horizon `Result` code to write to `X0` immediately (`0` when blocked,
    /// `TIMED_OUT` when `timeout == 0`, `INVALID_ADDRESS` on unaligned inputs).
    pub result_x0: u64,
    /// `true` iff the calling thread was blocked and must park until woken.
    pub blocked: bool,
    /// Monotonic wait generation allocated for this wait (used to arm
    /// `KTimeManager` when `blocked && timeout > 0`).
    pub wait_gen: u64,
}

/// Parameters for [`SyncTable::arbiter_wait`] (`svcWaitForAddress`).
#[derive(Debug, Clone, Copy)]
pub struct ArbiterWaitRequest {
    /// Guest address of the arbiter word.
    pub address: u64,
    /// Raw `ArbitrationType` (`0..=3`).
    pub arb_type: u32,
    /// Comparison value (`i32` in low 32 bits for `0..=2`, `u64` for `3`).
    pub raw_value: u64,
    /// Timeout in nanoseconds (`0` = immediate timeout, `< 0` = infinite, `> 0` = timed).
    pub timeout: i64,
}

/// Result of a sharded `svcWaitForAddress` (`0x34`) call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArbiterWaitOutcome {
    /// Raw Horizon `Result` code to write to `X0` immediately (`0` when blocked
    /// or woken during the shard-drop window, `INVALID_STATE` on predicate
    /// mismatch, `TIMED_OUT` when `timeout == 0` or raced timeout,
    /// `INVALID_ADDRESS` / `INVALID_ENUM_VALUE` on invalid inputs).
    pub result_x0: u64,
    /// `true` iff the calling thread was blocked and must park until woken.
    pub blocked: bool,
    /// Monotonic wait generation allocated for this wait (used to arm
    /// `KTimeManager` when `blocked && timeout > 0`).
    pub wait_gen: u64,
}

/// One `(mutex_addr, waiter_tid)` record tracked in a mutex owner's Level-3
/// leaf list for O(deg) priority inheritance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct HeldWaiter {
    mutex_addr: u64,
    waiter_tid: ThreadId,
}

/// Per-thread synchronization metadata indexed lock-free by [`ThreadId`].
#[repr(align(64))]
struct ThreadSyncSlot {
    /// Current dynamic priority mirrored from `KThread::priority`.
    priority: AtomicU8,
    /// Base priority mirrored from `KThread::base_priority` (`u8::MAX` if pinned).
    base_priority: AtomicU8,
    /// Current sharded wait state (`WAIT_STATE_*`).
    wait_state: AtomicU8,
    /// `true` iff the thread's active sharded condvar / transferred-mutex wait
    /// has a finite timeout (allowing `KTimeManager` to time it out).
    wait_has_timeout: AtomicBool,
    /// Userspace mutex tag (`X2` from `0x1A`/`0x1C`).
    user_mutex_tag: AtomicU32,
    /// Current PI owner `ThreadId` if this thread is blocked on a sharded mutex
    /// (`0` when none).
    waiting_owner: AtomicU32,
    /// Horizon result (`0`, `TIMED_OUT`, or `INVALID_HANDLE`) published before
    /// `advance_wake_gen` so a `0x1C` caller whose wait already ended after
    /// dropping `shard_b` observes the exact result without entering the kernel.
    pending_wake_result: AtomicU32,
    /// Seqlock control word for the lock-free 1-slot inline `HeldWaiter` fast
    /// path (`INLINE_BUSY_BIT` | `INLINE_FULL_BIT` | `(seq << 2)`).
    inline_ctrl: AtomicU32,
    /// Waiter `ThreadId` stored in the lock-free 1-slot inline `HeldWaiter`.
    inline_tid: AtomicU32,
    /// Number of entries in overflow `held_mutex_waiters` (O(1) skip when `0`).
    overflow_count: AtomicU32,
    /// Monotonic generation incremented on every wait start and wake.
    wake_gen: AtomicU64,
    /// Guest address of the condvar (`WAIT_STATE_CONDVAR`) or mutex
    /// (`WAIT_STATE_MUTEX` / `WAIT_STATE_CONDVAR_MUTEX`) this thread awaits.
    wait_addr: AtomicU64,
    /// Associated mutex guest address for an active `0x1C` condvar wait
    /// (read by `0x1D` during `WAIT_STATE_TRANSIT` to re-acquire the mutex).
    wait_mutex_addr: AtomicU64,
    /// Mutex address stored in the lock-free 1-slot inline `HeldWaiter`
    /// (`u64::MAX` when empty; valid 4-byte-aligned addresses never equal `u64::MAX`).
    inline_addr: AtomicU64,
    /// Level-3 leaf lock tracking overflow waiters (`>= 2` concurrent waiters
    /// held by this owner; zero heap allocations for `<= 4` overflow waiters).
    held_mutex_waiters: Mutex<InlineWaiters<HeldWaiter>>,
}

impl ThreadSyncSlot {
    fn new() -> Self {
        Self {
            priority: AtomicU8::new(44),
            base_priority: AtomicU8::new(44),
            wait_state: AtomicU8::new(WAIT_STATE_NONE),
            wait_has_timeout: AtomicBool::new(false),
            user_mutex_tag: AtomicU32::new(0),
            waiting_owner: AtomicU32::new(0),
            pending_wake_result: AtomicU32::new(0),
            inline_ctrl: AtomicU32::new(0),
            inline_tid: AtomicU32::new(0),
            overflow_count: AtomicU32::new(0),
            wake_gen: AtomicU64::new(0),
            wait_addr: AtomicU64::new(0),
            wait_mutex_addr: AtomicU64::new(0),
            inline_addr: AtomicU64::new(u64::MAX),
            held_mutex_waiters: Mutex::new(InlineWaiters::new()),
        }
    }

    fn lock_held(&self) -> MutexGuard<'_, InlineWaiters<HeldWaiter>> {
        self.held_mutex_waiters.lock()
    }

    /// Removes the lock-free inline `HeldWaiter` if it belongs to `mutex_addr`
    /// (and matches `waiter_tid` when `Some`). Caller must hold `SyncShard[mutex_addr]`,
    /// which guarantees no concurrent thread can add or remove entries for `mutex_addr`.
    fn try_remove_inline(&self, mutex_addr: u64, waiter_tid: Option<ThreadId>) -> bool {
        loop {
            let c = self.inline_ctrl.load(Ordering::Acquire);
            if (c & INLINE_BUSY_BIT) != 0 || (c & INLINE_FULL_BIT) == 0 {
                return false;
            }
            let addr = self.inline_addr.load(Ordering::Relaxed);
            let tid = self.inline_tid.load(Ordering::Relaxed);
            if addr != mutex_addr || waiter_tid.is_some_and(|w| w != tid) {
                return false;
            }
            let busy = (c & !INLINE_FULL_BIT) | INLINE_BUSY_BIT;
            if self
                .inline_ctrl
                .compare_exchange(c, busy, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                self.inline_addr.store(u64::MAX, Ordering::Relaxed);
                self.inline_tid.store(0, Ordering::Relaxed);
                let next_empty = c.wrapping_add(INLINE_SEQ_STEP) & !INLINE_STATE_MASK;
                self.inline_ctrl.store(next_empty, Ordering::Release);
                return true;
            }
        }
    }

    fn add_held_waiter(&self, mutex_addr: u64, waiter_tid: ThreadId) {
        if self.overflow_count.load(Ordering::Acquire) == 0 {
            let c = self.inline_ctrl.load(Ordering::Acquire);
            if (c & INLINE_STATE_MASK) == 0 {
                let busy = c | INLINE_BUSY_BIT;
                if self
                    .inline_ctrl
                    .compare_exchange(c, busy, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    self.inline_addr.store(mutex_addr, Ordering::Relaxed);
                    self.inline_tid.store(waiter_tid, Ordering::Relaxed);
                    let next_full =
                        (c.wrapping_add(INLINE_SEQ_STEP) & !INLINE_STATE_MASK) | INLINE_FULL_BIT;
                    self.inline_ctrl.store(next_full, Ordering::Release);
                    return;
                }
            }
        }
        let mut guard = self.lock_held();
        if !guard
            .iter()
            .any(|w| w.mutex_addr == mutex_addr && w.waiter_tid == waiter_tid)
        {
            guard.push(HeldWaiter {
                mutex_addr,
                waiter_tid,
            });
            #[allow(clippy::cast_possible_truncation)]
            self.overflow_count
                .store(guard.len() as u32, Ordering::Release);
        }
        drop(guard);
    }

    fn add_held_waiters_batch(&self, mutex_addr: u64, mut waiters: impl Iterator<Item = ThreadId>) {
        let Some(first) = waiters.next() else {
            return;
        };
        let Some(second) = waiters.next() else {
            self.add_held_waiter(mutex_addr, first);
            return;
        };
        let mut guard = self.lock_held();
        let before = guard.len();
        for waiter_tid in [first, second].into_iter().chain(waiters) {
            if !guard
                .iter()
                .any(|w| w.mutex_addr == mutex_addr && w.waiter_tid == waiter_tid)
            {
                guard.push(HeldWaiter {
                    mutex_addr,
                    waiter_tid,
                });
            }
        }
        if guard.len() != before {
            #[allow(clippy::cast_possible_truncation)]
            self.overflow_count
                .store(guard.len() as u32, Ordering::Release);
        }
        drop(guard);
    }

    fn remove_held_waiter(&self, mutex_addr: u64, waiter_tid: ThreadId) {
        if self.try_remove_inline(mutex_addr, Some(waiter_tid)) {
            return;
        }
        if self.overflow_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self.lock_held();
        guard.retain(|w| !(w.mutex_addr == mutex_addr && w.waiter_tid == waiter_tid));
        #[allow(clippy::cast_possible_truncation)]
        self.overflow_count
            .store(guard.len() as u32, Ordering::Release);
        drop(guard);
    }

    fn remove_all_for_mutex(&self, mutex_addr: u64) {
        let _ = self.try_remove_inline(mutex_addr, None);
        if self.overflow_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self.lock_held();
        guard.retain(|w| w.mutex_addr != mutex_addr);
        #[allow(clippy::cast_possible_truncation)]
        self.overflow_count
            .store(guard.len() as u32, Ordering::Release);
        drop(guard);
    }
}

#[derive(Debug, Default)]
struct ShardedMutexLock {
    pi_owner: Option<ThreadId>,
    waiters: InlineWaiters<ThreadId>,
}

#[derive(Default)]
struct SyncShardState {
    mutexes: FastIntMap<u64, ShardedMutexLock>,
    condvars: FastIntMap<u64, InlineWaiters<ThreadId>>,
    arbiters: FastIntMap<u64, InlineWaiters<ThreadId>>,
}

#[repr(align(64))]
struct SyncShard {
    inner: Mutex<SyncShardState>,
}

impl SyncShard {
    fn new() -> Self {
        Self {
            inner: Mutex::new(SyncShardState::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SyncShardState> {
        self.inner.lock()
    }
}

enum TwoShards<'a> {
    Same(MutexGuard<'a, SyncShardState>),
    Distinct {
        first: MutexGuard<'a, SyncShardState>,
        second: MutexGuard<'a, SyncShardState>,
        first_is_a: bool,
    },
}

impl TwoShards<'_> {
    fn shard_a_mut(&mut self) -> &mut SyncShardState {
        match self {
            Self::Same(g) => g,
            Self::Distinct {
                first,
                second,
                first_is_a,
            } => {
                if *first_is_a {
                    first
                } else {
                    second
                }
            }
        }
    }

    fn shard_b_mut(&mut self) -> &mut SyncShardState {
        match self {
            Self::Same(g) => g,
            Self::Distinct {
                first,
                second,
                first_is_a,
            } => {
                if *first_is_a {
                    second
                } else {
                    first
                }
            }
        }
    }
}

type SlotLeaf = Box<[ThreadSyncSlot; SLOT_CHUNK_SIZE]>;

struct SlotOverflowMid {
    children: Box<[OnceLock<SlotLeaf>; SLOT_RADIX]>,
}

impl SlotOverflowMid {
    fn new() -> Self {
        Self {
            children: boxed_array(|_| OnceLock::new()),
        }
    }
}

struct SlotOverflowUpper {
    children: Box<[OnceLock<SlotOverflowMid>; SLOT_RADIX]>,
}

impl SlotOverflowUpper {
    fn new() -> Self {
        Self {
            children: boxed_array(|_| OnceLock::new()),
        }
    }
}

struct SlotOverflowRoot {
    children: Box<[OnceLock<SlotOverflowUpper>; SLOT_RADIX]>,
}

impl SlotOverflowRoot {
    fn new() -> Self {
        Self {
            children: boxed_array(|_| OnceLock::new()),
        }
    }
}

/// 64-shard address-keyed mutex, condition-variable, and address-arbiter table
/// shared between [`KernelContext`] and the host-thread executor.
pub struct SyncTable {
    shards: Box<[SyncShard; SYNC_SHARDS]>,
    slots: Box<[OnceLock<SlotLeaf>; SLOT_CHUNKS]>,
    /// Lock-free 4-level radix overflow tree for `ThreadId >= SLOT_CHUNKS *
    /// SLOT_CHUNK_SIZE` so high IDs never alias live low slots.
    overflow_slots: OnceLock<SlotOverflowRoot>,
    /// Lock-free `handle_slot_index -> (raw_handle << 32) | tid` mirror of
    /// active thread handles for O(1) mutex-owner resolution.
    thread_handle_slots: Box<[AtomicU64; HANDLE_TABLE_SLOTS]>,
    /// Shared condvar bucket counts used by `try_signal_idle_condvar`.
    condvar_bucket_counts: Arc<[AtomicU32; ARBITER_BUCKETS]>,
    /// Shared arbiter bucket counts used by lock-free `svcSignalToAddress` fast
    /// paths.
    arbiter_bucket_counts: Arc<[AtomicU32; ARBITER_BUCKETS]>,
}

impl std::fmt::Debug for SyncTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SyncTable")
            .field("shards", &SYNC_SHARDS)
            .finish_non_exhaustive()
    }
}

fn boxed_array<T, const N: usize>(mut init: impl FnMut(usize) -> T) -> Box<[T; N]> {
    (0..N)
        .map(&mut init)
        .collect::<Vec<_>>()
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("boxed_array length matches N"))
}

const fn timed_out_code() -> u32 {
    u32::from_ne_bytes(
        ryujinx_horizon_common::kernel_result::TIMED_OUT
            .error_code()
            .to_ne_bytes(),
    )
}

const fn invalid_handle_code() -> u32 {
    u32::from_ne_bytes(
        ryujinx_horizon_common::kernel_result::INVALID_HANDLE
            .error_code()
            .to_ne_bytes(),
    )
}

const fn invalid_address_code() -> u32 {
    u32::from_ne_bytes(
        ryujinx_horizon_common::kernel_result::INVALID_ADDRESS
            .error_code()
            .to_ne_bytes(),
    )
}

const fn invalid_state_code() -> u32 {
    u32::from_ne_bytes(
        ryujinx_horizon_common::kernel_result::INVALID_STATE
            .error_code()
            .to_ne_bytes(),
    )
}

const fn invalid_enum_value_code() -> u32 {
    u32::from_ne_bytes(
        ryujinx_horizon_common::kernel_result::INVALID_ENUM_VALUE
            .error_code()
            .to_ne_bytes(),
    )
}

/// Evaluates the Horizon `svcWaitForAddress` guest-memory predicate for
/// `arb_type` (`0..=3`), applying the conditional atomic decrement for
/// `DecrementAndWaitIfLessThan` (`1`) only when `*address < value`.
fn eval_arbiter_condition<G: GuestContext>(
    guest: &mut G,
    address: u64,
    arb_type: u32,
    raw_value: u64,
) -> bool {
    if arb_type == 3 {
        let current = guest.atomic_load_u64(address).unwrap_or(0);
        return current == raw_value;
    }
    #[allow(clippy::cast_possible_truncation)]
    let value = i32::from_ne_bytes((raw_value as u32).to_ne_bytes());
    let current = if arb_type == 1 {
        // Horizon OS / Mesosphere `DecrementIfLessThan`: atomically decrement
        // `*address` ONLY when `cur < value`, returning the pre-decrement
        // value. When `cur >= value`, leave `*address` untouched.
        loop {
            let raw = guest.atomic_load_u32(address).unwrap_or(0);
            let cur = i32::from_ne_bytes(raw.to_ne_bytes());
            if cur >= value {
                break cur;
            }
            let dec = cur.wrapping_sub(1);
            let next_raw = u32::from_ne_bytes(dec.to_ne_bytes());
            match guest.atomic_compare_exchange_u32(address, raw, next_raw) {
                Some(Ok(_)) | None => break cur,
                Some(Err(_)) => {}
            }
        }
    } else {
        let raw = guest.atomic_load_u32(address).unwrap_or(0);
        i32::from_ne_bytes(raw.to_ne_bytes())
    };
    if arb_type == 2 {
        current == value
    } else {
        current < value
    }
}

impl SyncTable {
    /// Creates a new 64-shard synchronization table sharing
    /// `condvar_bucket_counts` and `arbiter_bucket_counts`.
    #[must_use]
    pub fn new(
        condvar_bucket_counts: Arc<[AtomicU32; ARBITER_BUCKETS]>,
        arbiter_bucket_counts: Arc<[AtomicU32; ARBITER_BUCKETS]>,
    ) -> Self {
        Self {
            shards: boxed_array(|_| SyncShard::new()),
            slots: boxed_array(|_| OnceLock::new()),
            overflow_slots: OnceLock::new(),
            thread_handle_slots: boxed_array(|_| AtomicU64::new(0)),
            condvar_bucket_counts,
            arbiter_bucket_counts,
        }
    }

    #[inline]
    fn slot(&self, tid: ThreadId) -> &ThreadSyncSlot {
        let idx = tid as usize;
        if idx < SLOT_CHUNKS * SLOT_CHUNK_SIZE {
            let chunk = self.slots[idx / SLOT_CHUNK_SIZE]
                .get_or_init(|| boxed_array(|_| ThreadSyncSlot::new()));
            &chunk[idx % SLOT_CHUNK_SIZE]
        } else {
            self.overflow_slot(tid)
        }
    }

    #[cold]
    fn overflow_slot(&self, tid: ThreadId) -> &ThreadSyncSlot {
        let [b0, b1, b2, b3] = tid.to_be_bytes();
        let root = self.overflow_slots.get_or_init(SlotOverflowRoot::new);
        let upper = root.children[usize::from(b0)].get_or_init(SlotOverflowUpper::new);
        let mid = upper.children[usize::from(b1)].get_or_init(SlotOverflowMid::new);
        let leaf =
            mid.children[usize::from(b2)].get_or_init(|| boxed_array(|_| ThreadSyncSlot::new()));
        &leaf[usize::from(b3)]
    }

    #[inline]
    fn may_be_pi_boosted(&self, tid: ThreadId) -> bool {
        let slot = self.slot(tid);
        let prio = slot.priority.load(Ordering::Acquire);
        let base = slot.base_priority.load(Ordering::Acquire);
        prio != base || base == u8::MAX
    }

    /// Updates `lock.pi_owner` to `owner`, migrating any existing waiters from
    /// the previous owner and returning `Some(old_owner)` if that previous
    /// owner may still hold a priority-inheritance boost.
    fn assign_mutex_pi_owner(
        &self,
        mutex_addr: u64,
        lock: &mut ShardedMutexLock,
        owner: ThreadId,
    ) -> Option<ThreadId> {
        let mut deboost = None;
        if let Some(old_owner) = lock.pi_owner {
            if old_owner != owner {
                self.transfer_mutex_pi_owner(mutex_addr, old_owner, owner, &lock.waiters);
                if self.may_be_pi_boosted(old_owner) {
                    deboost = Some(old_owner);
                }
            }
        }
        lock.pi_owner = Some(owner);
        deboost
    }

    /// Locks shard `a` and shard `b` in strict ascending shard-index order
    /// (locking once if `a == b`).
    fn lock_two(&self, a: usize, b: usize) -> TwoShards<'_> {
        match a.cmp(&b) {
            std::cmp::Ordering::Equal => TwoShards::Same(self.shards[a].lock()),
            std::cmp::Ordering::Less => TwoShards::Distinct {
                first: self.shards[a].lock(),
                second: self.shards[b].lock(),
                first_is_a: true,
            },
            std::cmp::Ordering::Greater => TwoShards::Distinct {
                first: self.shards[b].lock(),
                second: self.shards[a].lock(),
                first_is_a: false,
            },
        }
    }

    /// Mirrors a newly allocated thread handle into the lock-free lookup table.
    pub(crate) fn register_thread_handle(&self, handle: i32, tid: ThreadId) {
        if handle >> 30 != 0 {
            return;
        }
        let raw = u32::from_ne_bytes(handle.to_ne_bytes());
        let index = (raw & 0x7FFF) as usize;
        if index < HANDLE_TABLE_SLOTS {
            let packed = (u64::from(raw) << 32) | u64::from(tid);
            self.thread_handle_slots[index].store(packed, Ordering::Release);
        }
    }

    /// Clears a closed handle from the lock-free thread-handle lookup table.
    pub(crate) fn unregister_thread_handle(&self, handle: i32) {
        if handle >> 30 != 0 {
            return;
        }
        let raw = u32::from_ne_bytes(handle.to_ne_bytes());
        let index = (raw & 0x7FFF) as usize;
        if index < HANDLE_TABLE_SLOTS {
            let cur = self.thread_handle_slots[index].load(Ordering::Acquire);
            #[allow(clippy::cast_possible_truncation)]
            if (cur >> 32) as u32 == raw {
                self.thread_handle_slots[index].store(0, Ordering::Release);
            }
        }
    }

    /// Lock-free O(1) resolution of a Horizon thread handle from a guest mutex word.
    #[inline]
    #[must_use]
    pub fn resolve_thread_handle(&self, raw_handle: u32) -> Option<ThreadId> {
        let handle = i32::from_ne_bytes(raw_handle.to_ne_bytes());
        if handle >> 30 != 0 {
            return None;
        }
        let index = (raw_handle & 0x7FFF) as usize;
        let handle_id = handle >> 15;
        if handle_id == 0 || index >= HANDLE_TABLE_SLOTS {
            return None;
        }
        let packed = self.thread_handle_slots[index].load(Ordering::Acquire);
        #[allow(clippy::cast_possible_truncation)]
        if packed != 0 && (packed >> 32) as u32 == raw_handle {
            Some(packed as u32)
        } else {
            None
        }
    }

    /// Mirrors a thread's dynamic/base priority and pinned status from
    /// [`KernelContext`] into its lock-free [`ThreadSyncSlot`].
    pub(crate) fn sync_thread_priority(
        &self,
        tid: ThreadId,
        priority: usize,
        base_priority: usize,
        is_pinned: bool,
    ) {
        let slot = self.slot(tid);
        let p = u8::try_from(priority).unwrap_or(u8::MAX);
        let bp = if is_pinned {
            u8::MAX
        } else {
            u8::try_from(base_priority).unwrap_or(u8::MAX)
        };
        slot.priority.store(p, Ordering::Release);
        slot.base_priority.store(bp, Ordering::Release);
    }

    /// Returns `tid`'s cached unpinned base priority (`0..PRIORITIES_COUNT`),
    /// or `None` if `tid` is preemption-pinned (`u8::MAX`).
    #[inline]
    #[must_use]
    pub fn cached_base_priority(&self, tid: ThreadId) -> Option<u8> {
        let bp = self.slot(tid).base_priority.load(Ordering::Acquire);
        #[allow(clippy::cast_possible_truncation)]
        (bp < PRIORITIES_COUNT as u8).then_some(bp)
    }

    /// Allocates the next globally monotonic wait generation for `tid`.
    #[inline]
    pub(crate) fn advance_wake_gen(&self, tid: ThreadId) -> u64 {
        self.slot(tid).wake_gen.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Returns `tid`'s current monotonic wait generation (lock-free).
    #[inline]
    #[must_use]
    pub fn current_wake_gen(&self, tid: ThreadId) -> u64 {
        self.slot(tid).wake_gen.load(Ordering::Acquire)
    }

    /// Invokes `f(waiter_tid)` for every waiter queued on a sharded mutex
    /// currently owned by `owner_tid` (lock-free 1-slot inline fast path plus
    /// Level-3 overflow leaf lock when `overflow_count != 0`).
    pub(crate) fn for_each_held_waiter(&self, owner_tid: ThreadId, mut f: impl FnMut(ThreadId)) {
        let slot = self.slot(owner_tid);
        let mut inline_waiter = None;
        loop {
            let c1 = slot.inline_ctrl.load(Ordering::Acquire);
            if (c1 & INLINE_BUSY_BIT) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if (c1 & INLINE_FULL_BIT) == 0 {
                break;
            }
            let wtid = slot.inline_tid.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let c2 = slot.inline_ctrl.load(Ordering::Relaxed);
            if c1 == c2 {
                inline_waiter = Some(wtid);
                break;
            }
        }
        if let Some(wtid) = inline_waiter {
            f(wtid);
        }
        if slot.overflow_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let guard = slot.lock_held();
        for entry in guard.iter() {
            f(entry.waiter_tid);
        }
        drop(guard);
    }

    /// Returns the PI owner of the sharded mutex `tid` is currently waiting on,
    /// if any (lock-free).
    #[inline]
    pub(crate) fn waiting_owner(&self, tid: ThreadId) -> Option<ThreadId> {
        let owner = self.slot(tid).waiting_owner.load(Ordering::Acquire);
        (owner != 0).then_some(owner)
    }

    /// Lock-free diagnostic summary of any active sharded wait for `tid`.
    #[must_use]
    pub(crate) fn describe_wait(&self, tid: ThreadId) -> Option<String> {
        let slot = self.slot(tid);
        let state = slot.wait_state.load(Ordering::Acquire);
        let addr = slot.wait_addr.load(Ordering::Acquire);
        match state {
            WAIT_STATE_MUTEX => Some(format!("sharded_mutex({addr:#x})")),
            WAIT_STATE_CONDVAR => Some(format!("sharded_condvar({addr:#x})")),
            WAIT_STATE_CONDVAR_MUTEX => Some(format!("sharded_condvar_mutex({addr:#x})")),
            WAIT_STATE_TRANSIT => Some(format!("sharded_transit({addr:#x})")),
            WAIT_STATE_ARBITER => Some(format!("sharded_arbiter({addr:#x})")),
            _ => None,
        }
    }

    /// Sharded `svcArbitrateLock` (`0x1A`): checks `*address` under the address's
    /// shard lock and only acquires `KernelContext` when the thread must block.
    ///
    /// Keeps `SyncShard` held across `block_sharded_waiter_for_gen` and
    /// authoritative priority-inheritance checks (strict lock order
    /// `SyncShard -> KernelContext`) so no concurrent `svcSetThreadPriority`,
    /// transitive PI, or `0x1B` unlock can observe `tid` queued while still
    /// runnable or with stale mirrored priorities. Returns `true` if `tid` was
    /// blocked.
    pub fn arbitrate_lock<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &G,
        hooks: &mut H,
        tid: ThreadId,
        owner_handle: u32,
        address: u64,
        requester_tag: u32,
    ) -> bool {
        let slot = self.slot(tid);
        slot.user_mutex_tag.store(requester_tag, Ordering::Release);

        let shard_idx = sync_shard_index(address);
        let mut shard = self.shards[shard_idx].lock();
        let mutex_value = guest.atomic_load_u32(address).unwrap_or(0);
        if mutex_value != (owner_handle | MUTEX_HAS_LISTENERS_MASK) {
            drop(shard);
            return false;
        }

        let owner_tid = self.resolve_thread_handle(owner_handle);
        let wait_gen = self.advance_wake_gen(tid);

        let mut deboost_old_owner = None;
        let lock = shard.mutexes.entry(address).or_default();
        if let Some(owner) = owner_tid {
            deboost_old_owner = self.assign_mutex_pi_owner(address, lock, owner);
            self.slot(owner).add_held_waiter(address, tid);
            slot.waiting_owner.store(owner, Ordering::Release);
        }
        lock.waiters.push(tid);
        slot.wait_has_timeout.store(false, Ordering::Release);
        slot.wait_addr.store(address, Ordering::Release);
        slot.wait_state.store(WAIT_STATE_MUTEX, Ordering::Release);

        let waiter_prio = slot.priority.load(Ordering::Acquire);
        let mirrored_need_pi = owner_tid
            .is_some_and(|owner| waiter_prio < self.slot(owner).priority.load(Ordering::Acquire));

        // Strict lock order: `SyncShard` -> `KernelContext`. Hold `shard`
        // across `block_sharded_waiter_for_gen` and authoritative PI checks so
        // (1) a concurrent `svcSetThreadPriority(tid)` or transitive PI cannot
        // observe `tid.is_runnable() == true` after `tid` joined `lock.waiters`
        // and stop before boosting `owner`, (2) live `KernelContext` priorities
        // catch any concurrent `svcSetThreadPriority(owner, lower_prio)` racing
        // with mirrored `slot.priority`, and (3) `pop_mutex_handoff` observes
        // the boosted priority before checking `may_be_pi_boosted`.
        let mut blocked = false;
        hooks.with_kernel(|kernel| {
            blocked = kernel.block_sharded_waiter_for_gen(tid, false, WaitKind::Plain, wait_gen);
            if let Some(old_owner) = deboost_old_owner {
                kernel.update_priority_inheritance_pub(old_owner, None);
            }
            if let Some(owner) = owner_tid {
                let need_pi = mirrored_need_pi
                    || kernel
                        .thread(tid)
                        .zip(kernel.thread(owner))
                        .is_some_and(|(w, o)| w.priority < o.priority);
                if need_pi {
                    kernel.update_priority_inheritance_pub(owner, None);
                }
            }
        });
        drop(shard);
        blocked
    }

    /// Sharded `svcArbitrateUnlock` (`0x1B`): releases the address-keyed mutex
    /// under its shard lock, dropping the shard before invoking `KernelContext`,
    /// and bypassing `KernelContext` completely when zero waiters remain and no
    /// PI de-boost is needed.
    pub fn arbitrate_unlock<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &mut G,
        hooks: &mut H,
        current_tid: ThreadId,
        address: u64,
    ) {
        let shard_idx = sync_shard_index(address);
        let mut shard = self.shards[shard_idx].lock();
        let (mutex_word, unlock_action) = self.pop_mutex_handoff(&mut shard, address);
        guest.atomic_store_u32(address, mutex_word);
        drop(shard);
        if unlock_action.needs_kernel() {
            hooks.with_kernel(|kernel| {
                unlock_action.apply_in_kernel(kernel, Some(current_tid));
            });
        }
    }

    /// Sharded `svcWaitProcessWideKeyAtomic` (`0x1C`): locks both shards in
    /// ascending order, registers the condvar waiter, releases the mutex, and
    /// blocks `tid` atomically under `KernelContext`.
    pub fn condvar_wait<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &mut G,
        hooks: &mut H,
        tid: ThreadId,
        req: CondVarWaitRequest,
    ) -> CondVarWaitOutcome {
        let CondVarWaitRequest {
            mutex,
            cond_var,
            tag,
            timeout,
        } = req;
        if (mutex & 3) != 0 || (cond_var & 3) != 0 {
            return CondVarWaitOutcome {
                result_x0: u64::from(invalid_address_code()),
                blocked: false,
                wait_gen: 0,
            };
        }
        let slot = self.slot(tid);
        slot.user_mutex_tag.store(tag, Ordering::Release);

        if timeout == 0 {
            // Zero timeout releases the mutex and immediately returns `TimedOut`
            // without registering on `cond_var` or blocking.
            self.arbitrate_unlock(guest, hooks, tid, mutex);
            return CondVarWaitOutcome {
                result_x0: u64::from(timed_out_code()),
                blocked: false,
                wait_gen: 0,
            };
        }

        let s_m = sync_shard_index(mutex);
        let s_c = sync_shard_index(cond_var);
        let mut two = self.lock_two(s_m, s_c);

        let wait_gen = self.advance_wake_gen(tid);
        let has_timeout = timeout > 0 && timeout < SENTINEL_INFINITE_TIMEOUT_NS;

        // Announce waiter into shared bucket counter BEFORE storing `*cond_var = 1`
        // so `try_signal_idle_condvar` cannot clobber the published word.
        announce_condvar_waiter_in_buckets(&self.condvar_bucket_counts, cond_var);
        two.shard_b_mut()
            .condvars
            .entry(cond_var)
            .or_default()
            .push(tid);
        slot.wait_mutex_addr.store(mutex, Ordering::Release);
        slot.wait_has_timeout.store(has_timeout, Ordering::Release);
        slot.wait_addr.store(cond_var, Ordering::Release);
        slot.wait_state.store(WAIT_STATE_CONDVAR, Ordering::Release);
        guest.atomic_store_u32(cond_var, 1);

        let (mutex_word, unlock_action) = self.pop_mutex_handoff(two.shard_a_mut(), mutex);
        guest.atomic_store_u32(mutex, mutex_word);

        // Release BOTH `shard_a` (mutex) and `shard_b` (condvar) BEFORE
        // acquiring `KernelContext` so concurrent `0x1D` signals on `cond_var`
        // never stall behind the global kernel lock. `wait_gen` guards the
        // window: if a racing `0x1D`/`0x1B`/timeout already popped `tid` and
        // advanced `wake_gen`, we skip blocking (and skip `KernelContext`
        // completely when `!unlock_action.needs_kernel()`).
        drop(two);

        if !unlock_action.needs_kernel() && self.current_wake_gen(tid) != wait_gen {
            let result = slot.pending_wake_result.load(Ordering::Acquire);
            return CondVarWaitOutcome {
                result_x0: u64::from(result),
                blocked: false,
                wait_gen: 0,
            };
        }

        let mut blocked = false;
        hooks.with_kernel(|kernel| {
            blocked =
                kernel.block_sharded_waiter_for_gen(tid, has_timeout, WaitKind::CondVar, wait_gen);
            unlock_action.apply_in_kernel(kernel, Some(tid));
        });

        if !blocked {
            let result = slot.pending_wake_result.load(Ordering::Acquire);
            return CondVarWaitOutcome {
                result_x0: u64::from(result),
                blocked: false,
                wait_gen: 0,
            };
        }

        CondVarWaitOutcome {
            result_x0: 0,
            blocked: true,
            wait_gen,
        }
    }

    /// Sharded `svcSignalProcessWideKey` (`0x1D`) with ticket-safe held-mutex
    /// scheduler bypass: when the mutex is held and `waiter_prio >= owner_prio`,
    /// moves the waiter from the condvar shard to the mutex shard without ever
    /// acquiring `KernelContext`.
    pub fn condvar_signal<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &mut G,
        hooks: &mut H,
        current_tid: ThreadId,
        cond_var: u64,
        count: i32,
    ) {
        let mut stack_buf = [0 as ThreadId; 8];
        let mut stack_len = 0usize;
        let mut overflow: Vec<ThreadId> = Vec::new();

        {
            let shard_idx = sync_shard_index(cond_var);
            let mut shard = self.shards[shard_idx].lock();
            let mut popped = 0u32;
            self.pop_condvar_waiters(&mut shard, cond_var, count, |wtid| {
                // Mark `WAIT_STATE_TRANSIT` BEFORE dropping the condvar shard so
                // any concurrent timeout waits for the transfer to settle.
                self.slot(wtid)
                    .wait_state
                    .store(WAIT_STATE_TRANSIT, Ordering::Release);
                popped += 1;
                if stack_len < stack_buf.len() {
                    stack_buf[stack_len] = wtid;
                    stack_len += 1;
                } else {
                    overflow.push(wtid);
                }
            });
            if popped > 0 {
                self.condvar_bucket_counts[arbiter_bucket_index(cond_var)]
                    .fetch_sub(popped, Ordering::Release);
            } else {
                guest.atomic_store_u32(cond_var, 0);
                drop(shard);
                return;
            }
            drop(shard);
        }

        for &wtid in &stack_buf[..stack_len] {
            self.try_acquire_mutex_sharded(guest, hooks, current_tid, wtid);
        }
        for &wtid in &overflow {
            self.try_acquire_mutex_sharded(guest, hooks, current_tid, wtid);
        }
    }

    /// Sharded `svcWaitForAddress` (`0x34`): validates arguments lock-free,
    /// performs the Dekker `SeqCst` bucket announcement and Horizon guest-word
    /// predicate check under a single `SyncShard`, and drops the shard BEFORE
    /// calling `KernelContext` so concurrent `0x35` signals never convoy behind
    /// the global kernel lock.
    pub fn arbiter_wait<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &mut G,
        hooks: &mut H,
        tid: ThreadId,
        req: ArbiterWaitRequest,
    ) -> ArbiterWaitOutcome {
        let ArbiterWaitRequest {
            address,
            arb_type,
            raw_value,
            timeout,
        } = req;
        if arb_type > 3 {
            return ArbiterWaitOutcome {
                result_x0: u64::from(invalid_enum_value_code()),
                blocked: false,
                wait_gen: 0,
            };
        }
        let align_mask = if arb_type == 3 { 7 } else { 3 };
        if (address & align_mask) != 0 {
            return ArbiterWaitOutcome {
                result_x0: u64::from(invalid_address_code()),
                blocked: false,
                wait_gen: 0,
            };
        }

        let shard_idx = sync_shard_index(address);
        let bucket = arbiter_bucket_index(address);
        let mut shard = self.shards[shard_idx].lock();

        // Dekker `SeqCst` entry: announce this waiter BEFORE reading/CASing
        // guest memory so a concurrent lock-free `svcSignalToAddress` (`Signal`
        // or `SignalAndIncrementIfEqual`) cannot observe `bucket == 0` after
        // modifying `*address`.
        self.arbiter_bucket_counts[bucket].fetch_add(1, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);

        if !eval_arbiter_condition(guest, address, arb_type, raw_value) {
            self.arbiter_bucket_counts[bucket].fetch_sub(1, Ordering::Release);
            drop(shard);
            return ArbiterWaitOutcome {
                result_x0: u64::from(invalid_state_code()),
                blocked: false,
                wait_gen: 0,
            };
        }
        if timeout == 0 {
            self.arbiter_bucket_counts[bucket].fetch_sub(1, Ordering::Release);
            drop(shard);
            return ArbiterWaitOutcome {
                result_x0: u64::from(timed_out_code()),
                blocked: false,
                wait_gen: 0,
            };
        }

        let slot = self.slot(tid);
        let wait_gen = self.advance_wake_gen(tid);
        let has_timeout = timeout > 0 && timeout < SENTINEL_INFINITE_TIMEOUT_NS;
        shard.arbiters.entry(address).or_default().push(tid);
        slot.wait_has_timeout.store(has_timeout, Ordering::Release);
        slot.wait_addr.store(address, Ordering::Release);
        slot.wait_state.store(WAIT_STATE_ARBITER, Ordering::Release);
        drop(shard);

        if self.current_wake_gen(tid) != wait_gen {
            let result = slot.pending_wake_result.load(Ordering::Acquire);
            return ArbiterWaitOutcome {
                result_x0: u64::from(result),
                blocked: false,
                wait_gen: 0,
            };
        }

        let mut blocked = false;
        hooks.with_kernel(|kernel| {
            blocked =
                kernel.block_sharded_waiter_for_gen(tid, has_timeout, WaitKind::Arbiter, wait_gen);
        });

        if !blocked {
            let result = slot.pending_wake_result.load(Ordering::Acquire);
            return ArbiterWaitOutcome {
                result_x0: u64::from(result),
                blocked: false,
                wait_gen: 0,
            };
        }

        ArbiterWaitOutcome {
            result_x0: 0,
            blocked: true,
            wait_gen,
        }
    }

    /// Sharded `svcSignalToAddress` (`0x35`): validates arguments lock-free,
    /// executes any conditional guest-word CAS (`SignalAndIncrementIfEqual` /
    /// `SignalAndModifyIfEqual`) and pops up to `count` (`<= 0` = all)
    /// highest-priority waiters under a single `SyncShard`, drops the shard,
    /// and skips `KernelContext` completely when zero waiters were popped.
    pub fn arbiter_signal<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &mut G,
        hooks: &mut H,
        address: u64,
        sig_type: u32,
        value: i32,
        count: i32,
    ) -> u64 {
        if (address & 3) != 0 {
            return u64::from(invalid_address_code());
        }
        if sig_type > 2 {
            return u64::from(invalid_enum_value_code());
        }

        let shard_idx = sync_shard_index(address);
        let mut shard = self.shards[shard_idx].lock();

        if sig_type == 1 {
            let expected = u32::from_ne_bytes(value.to_ne_bytes());
            let next = u32::from_ne_bytes(value.wrapping_add(1).to_ne_bytes());
            if !matches!(
                guest.atomic_compare_exchange_u32(address, expected, next),
                Some(Ok(_))
            ) {
                drop(shard);
                return u64::from(invalid_state_code());
            }
        } else if sig_type == 2 {
            let waiting_len = shard.arbiters.get(&address).map_or(0, InlineWaiters::len);
            let waiting = i32::try_from(waiting_len).unwrap_or(i32::MAX);
            let addend = if waiting > 0 {
                if count <= 0 {
                    -2
                } else if waiting <= count {
                    -1
                } else {
                    0
                }
            } else {
                1
            };
            let expected = u32::from_ne_bytes(value.to_ne_bytes());
            let next = u32::from_ne_bytes(value.wrapping_add(addend).to_ne_bytes());
            if !matches!(
                guest.atomic_compare_exchange_u32(address, expected, next),
                Some(Ok(_))
            ) {
                drop(shard);
                return u64::from(invalid_state_code());
            }
        }

        let mut stack_buf = [(0 as ThreadId, 0u64); 8];
        let mut stack_len = 0usize;
        let mut overflow: Vec<(ThreadId, u64)> = Vec::new();
        let mut popped = 0u32;

        self.pop_priority_waiters(&mut shard.arbiters, address, count, |wtid| {
            let wslot = self.slot(wtid);
            wslot.pending_wake_result.store(0, Ordering::Release);
            let wake_gen = self.advance_wake_gen(wtid);
            wslot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
            popped += 1;
            if stack_len < stack_buf.len() {
                stack_buf[stack_len] = (wtid, wake_gen);
                stack_len += 1;
            } else {
                overflow.push((wtid, wake_gen));
            }
        });
        if popped > 0 {
            self.arbiter_bucket_counts[arbiter_bucket_index(address)]
                .fetch_sub(popped, Ordering::Release);
        }
        drop(shard);

        if popped == 0 {
            return 0;
        }
        hooks.with_kernel(|kernel| {
            for &(wtid, wgen) in &stack_buf[..stack_len] {
                kernel.wake_sharded_waiter_with_gen(wtid, 0, wgen);
            }
            for &(wtid, wgen) in &overflow {
                kernel.wake_sharded_waiter_with_gen(wtid, 0, wgen);
            }
        });
        0
    }

    /// Attempts to time out a sharded `0x1C`/`0x34` wait (`WAIT_STATE_CONDVAR`,
    /// `WAIT_STATE_CONDVAR_MUTEX`, or `WAIT_STATE_ARBITER`) for `(tid,
    /// generation)`.
    ///
    /// Returns `Some(woke)` when the wait was handled (or already ended) by the
    /// sharded table, or `None` if `tid` is not in a sharded wait (caller should
    /// fall back to `KernelContext` for sleep/sync/IPC waits).
    pub fn try_timeout_for_generation<H: KernelSyncHooks>(
        &self,
        hooks: &mut H,
        tid: ThreadId,
        generation: u64,
    ) -> Option<bool> {
        let slot = self.slot(tid);
        let mut transit_spins = 0u32;
        loop {
            // Read `wait_state` BEFORE `wake_gen`: wakers advance `wake_gen`
            // (`AcqRel`) before clearing `wait_state` to `WAIT_STATE_NONE`
            // (`Release`) and dropping the shard. Checking in reverse order
            // guarantees that observing `WAIT_STATE_NONE` after a sharded wake
            // also observes the new `wake_gen` and returns `Some(false)` rather
            // than falling back to `KernelContext` before the wake lands.
            let state = slot.wait_state.load(Ordering::Acquire);
            if slot.wake_gen.load(Ordering::Acquire) != generation {
                return Some(false);
            }
            if state == WAIT_STATE_TRANSIT {
                pause_for_transit(&mut transit_spins);
                continue;
            }
            if state == WAIT_STATE_NONE || state == WAIT_STATE_MUTEX {
                return None;
            }
            let addr = slot.wait_addr.load(Ordering::Acquire);
            let shard_idx = sync_shard_index(addr);
            let shard = self.shards[shard_idx].lock();

            if slot.wake_gen.load(Ordering::Acquire) != generation {
                drop(shard);
                return Some(false);
            }
            let cur_state = slot.wait_state.load(Ordering::Acquire);
            let cur_addr = slot.wait_addr.load(Ordering::Acquire);
            if cur_state == WAIT_STATE_TRANSIT || cur_addr != addr {
                drop(shard);
                if cur_state == WAIT_STATE_TRANSIT {
                    pause_for_transit(&mut transit_spins);
                }
                continue;
            }

            if cur_state == WAIT_STATE_CONDVAR {
                return Some(
                    self.timeout_condvar_in_shard(shard, hooks, slot, tid, addr, generation),
                );
            }

            if cur_state == WAIT_STATE_CONDVAR_MUTEX {
                return Some(
                    self.timeout_mutex_in_shard(shard, hooks, slot, tid, addr, generation),
                );
            }

            if cur_state == WAIT_STATE_ARBITER {
                return Some(
                    self.timeout_arbiter_in_shard(shard, hooks, slot, tid, addr, generation),
                );
            }

            drop(shard);
            return None;
        }
    }

    fn timeout_arbiter_in_shard<H: KernelSyncHooks>(
        &self,
        mut shard: MutexGuard<'_, SyncShardState>,
        hooks: &mut H,
        slot: &ThreadSyncSlot,
        tid: ThreadId,
        addr: u64,
        generation: u64,
    ) -> bool {
        if !slot.wait_has_timeout.load(Ordering::Acquire) {
            drop(shard);
            return false;
        }
        let mut removed = false;
        if let Some(queue) = shard.arbiters.get_mut(&addr) {
            let before = queue.len();
            queue.retain(|&wtid| wtid != tid);
            removed = queue.len() != before;
            if queue.is_empty() {
                shard.arbiters.remove(&addr);
            }
        }
        if !removed {
            drop(shard);
            return false;
        }
        self.arbiter_bucket_counts[arbiter_bucket_index(addr)].fetch_sub(1, Ordering::Release);
        slot.pending_wake_result
            .store(timed_out_code(), Ordering::Release);
        let wake_gen = self.advance_wake_gen(tid);
        slot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
        drop(shard);
        let mut woke = false;
        hooks.with_kernel(|kernel| {
            woke = kernel.complete_sharded_timeout_with_gen(tid, generation, wake_gen);
        });
        woke
    }

    fn timeout_condvar_in_shard<H: KernelSyncHooks>(
        &self,
        mut shard: MutexGuard<'_, SyncShardState>,
        hooks: &mut H,
        slot: &ThreadSyncSlot,
        tid: ThreadId,
        addr: u64,
        generation: u64,
    ) -> bool {
        if !slot.wait_has_timeout.load(Ordering::Acquire) {
            drop(shard);
            return false;
        }
        let mut removed = false;
        if let Some(queue) = shard.condvars.get_mut(&addr) {
            let before = queue.len();
            queue.retain(|&wtid| wtid != tid);
            removed = queue.len() != before;
            if queue.is_empty() {
                shard.condvars.remove(&addr);
            }
        }
        if !removed {
            drop(shard);
            return false;
        }
        self.condvar_bucket_counts[arbiter_bucket_index(addr)].fetch_sub(1, Ordering::Release);
        slot.pending_wake_result
            .store(timed_out_code(), Ordering::Release);
        let wake_gen = self.advance_wake_gen(tid);
        slot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
        drop(shard);
        let mut woke = false;
        hooks.with_kernel(|kernel| {
            woke = kernel.complete_sharded_timeout_with_gen(tid, generation, wake_gen);
        });
        woke
    }

    fn timeout_mutex_in_shard<H: KernelSyncHooks>(
        &self,
        mut shard: MutexGuard<'_, SyncShardState>,
        hooks: &mut H,
        slot: &ThreadSyncSlot,
        tid: ThreadId,
        addr: u64,
        generation: u64,
    ) -> bool {
        if !slot.wait_has_timeout.load(Ordering::Acquire) {
            drop(shard);
            return false;
        }
        let mut removed = false;
        let mut old_owner = None;
        if let Some(lock) = shard.mutexes.get_mut(&addr) {
            let before = lock.waiters.len();
            lock.waiters.retain(|&wtid| wtid != tid);
            removed = lock.waiters.len() != before;
            if removed {
                old_owner = lock.pi_owner;
                if lock.waiters.is_empty() {
                    lock.pi_owner = None;
                    shard.mutexes.remove(&addr);
                }
            }
        }
        if !removed {
            drop(shard);
            return false;
        }
        if let Some(owner) = old_owner {
            self.slot(owner).remove_held_waiter(addr, tid);
        }
        slot.pending_wake_result
            .store(timed_out_code(), Ordering::Release);
        let wake_gen = self.advance_wake_gen(tid);
        slot.waiting_owner.store(0, Ordering::Release);
        slot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
        drop(shard);
        let mut woke = false;
        hooks.with_kernel(|kernel| {
            woke = kernel.complete_sharded_timeout_with_gen(tid, generation, wake_gen);
            if let Some(owner) = old_owner {
                kernel.update_priority_inheritance_pub(owner, None);
            }
        });
        woke
    }

    /// Removes `tid` from any sharded wait queue on thread retirement/exit.
    ///
    /// Must be called BEFORE acquiring `KernelContext` to preserve strict lock
    /// order. Returns any mutex PI owner whose dynamic priority may need
    /// recomputation.
    #[must_use]
    pub fn remove_thread_waiter(&self, tid: ThreadId) -> Option<ThreadId> {
        let slot = self.slot(tid);
        let mut transit_spins = 0u32;
        loop {
            let state = slot.wait_state.load(Ordering::Acquire);
            if state == WAIT_STATE_NONE {
                return None;
            }
            if state == WAIT_STATE_TRANSIT {
                pause_for_transit(&mut transit_spins);
                continue;
            }
            let addr = slot.wait_addr.load(Ordering::Acquire);
            let shard_idx = sync_shard_index(addr);
            let mut shard = self.shards[shard_idx].lock();
            let cur_state = slot.wait_state.load(Ordering::Acquire);
            let cur_addr = slot.wait_addr.load(Ordering::Acquire);
            if cur_state == WAIT_STATE_TRANSIT || cur_addr != addr {
                drop(shard);
                if cur_state == WAIT_STATE_TRANSIT {
                    pause_for_transit(&mut transit_spins);
                }
                continue;
            }
            match cur_state {
                WAIT_STATE_CONDVAR => {
                    let mut removed = false;
                    if let Some(queue) = shard.condvars.get_mut(&addr) {
                        let before = queue.len();
                        queue.retain(|&wtid| wtid != tid);
                        removed = queue.len() != before;
                        if queue.is_empty() {
                            shard.condvars.remove(&addr);
                        }
                    }
                    if removed {
                        self.condvar_bucket_counts[arbiter_bucket_index(addr)]
                            .fetch_sub(1, Ordering::Release);
                    }
                    slot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
                    drop(shard);
                    return None;
                }
                WAIT_STATE_ARBITER => {
                    let mut removed = false;
                    if let Some(queue) = shard.arbiters.get_mut(&addr) {
                        let before = queue.len();
                        queue.retain(|&wtid| wtid != tid);
                        removed = queue.len() != before;
                        if queue.is_empty() {
                            shard.arbiters.remove(&addr);
                        }
                    }
                    if removed {
                        self.arbiter_bucket_counts[arbiter_bucket_index(addr)]
                            .fetch_sub(1, Ordering::Release);
                    }
                    slot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
                    drop(shard);
                    return None;
                }
                WAIT_STATE_MUTEX | WAIT_STATE_CONDVAR_MUTEX => {
                    let mut old_owner = None;
                    if let Some(lock) = shard.mutexes.get_mut(&addr) {
                        let before = lock.waiters.len();
                        lock.waiters.retain(|&wtid| wtid != tid);
                        if lock.waiters.len() != before {
                            old_owner = lock.pi_owner;
                            if lock.waiters.is_empty() {
                                lock.pi_owner = None;
                                shard.mutexes.remove(&addr);
                            }
                        }
                    }
                    if let Some(owner) = old_owner {
                        self.slot(owner).remove_held_waiter(addr, tid);
                    }
                    slot.waiting_owner.store(0, Ordering::Release);
                    slot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
                    drop(shard);
                    return old_owner;
                }
                _ => {
                    drop(shard);
                    return None;
                }
            }
        }
    }

    fn try_acquire_mutex_sharded<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &mut G,
        hooks: &mut H,
        current_tid: ThreadId,
        waiter_tid: ThreadId,
    ) {
        let slot_w = self.slot(waiter_tid);
        let mutex_addr = slot_w.wait_mutex_addr.load(Ordering::Acquire);
        let tag = slot_w.user_mutex_tag.load(Ordering::Acquire);
        let shard_idx = sync_shard_index(mutex_addr);
        let mut shard = self.shards[shard_idx].lock();

        let wake_result = loop {
            let Some(mutex_value) = guest.atomic_load_u32(mutex_addr) else {
                break Some(0u32);
            };
            let owner_tid = if mutex_value == 0 {
                None
            } else {
                let owner_handle = mutex_value & !MUTEX_HAS_LISTENERS_MASK;
                let Some(owner) = self.resolve_thread_handle(owner_handle) else {
                    break Some(invalid_handle_code());
                };
                Some(owner)
            };
            let new_value = if mutex_value == 0 {
                tag
            } else {
                mutex_value | MUTEX_HAS_LISTENERS_MASK
            };
            match guest.atomic_compare_exchange_u32(mutex_addr, mutex_value, new_value) {
                Some(Ok(_)) => {
                    if let Some(owner) = owner_tid {
                        let lock = shard.mutexes.entry(mutex_addr).or_default();
                        let deboost_old_owner = self.assign_mutex_pi_owner(mutex_addr, lock, owner);
                        lock.waiters.push(waiter_tid);
                        self.slot(owner).add_held_waiter(mutex_addr, waiter_tid);
                        slot_w.waiting_owner.store(owner, Ordering::Release);
                        slot_w.wait_addr.store(mutex_addr, Ordering::Release);
                        slot_w
                            .wait_state
                            .store(WAIT_STATE_CONDVAR_MUTEX, Ordering::Release);

                        // Ticket-safe held-mutex scheduler bypass: only lock
                        // `KernelContext` if priority inheritance must boost
                        // `owner` or de-boost a replaced PI owner. Keep `shard`
                        // held across PI updates so `pop_mutex_handoff` sees
                        // the boosted priority before checking `may_be_pi_boosted`.
                        let waiter_prio = slot_w.priority.load(Ordering::Acquire);
                        let owner_prio = self.slot(owner).priority.load(Ordering::Acquire);
                        let need_boost = waiter_prio < owner_prio;
                        if need_boost || deboost_old_owner.is_some() {
                            hooks.with_kernel(|kernel| {
                                if let Some(old_owner) = deboost_old_owner {
                                    kernel.update_priority_inheritance_pub(old_owner, None);
                                }
                                if need_boost {
                                    kernel
                                        .update_priority_inheritance_pub(owner, Some(current_tid));
                                }
                            });
                        }
                        break None;
                    }
                    break Some(0u32);
                }
                Some(Err(_)) => {}
                None => break Some(0u32),
            }
        };

        if let Some(result) = wake_result {
            // Publish `pending_wake_result` and advance `wake_gen` BEFORE
            // clearing `WAIT_STATE_TRANSIT` and dropping `shard` so any racing
            // timeout returns `Some(false)` and any racing `0x1C` caller that
            // has not yet entered `KernelContext` observes the exact result.
            slot_w.pending_wake_result.store(result, Ordering::Release);
            let wake_gen = self.advance_wake_gen(waiter_tid);
            slot_w.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
            drop(shard);
            hooks.with_kernel(|kernel| {
                kernel.wake_sharded_waiter_with_gen(waiter_tid, result, wake_gen);
            });
        } else {
            drop(shard);
        }
    }

    fn transfer_mutex_pi_owner(
        &self,
        mutex_addr: u64,
        old_owner: ThreadId,
        new_owner: ThreadId,
        waiters: &InlineWaiters<ThreadId>,
    ) {
        self.slot(old_owner).remove_all_for_mutex(mutex_addr);
        if !waiters.is_empty() {
            self.slot(new_owner)
                .add_held_waiters_batch(mutex_addr, waiters.iter().copied());
            for &wtid in waiters.iter() {
                self.slot(wtid)
                    .waiting_owner
                    .store(new_owner, Ordering::Release);
            }
        }
    }

    fn pop_condvar_waiters(
        &self,
        shard: &mut SyncShardState,
        address: u64,
        count: i32,
        on_pop: impl FnMut(ThreadId),
    ) {
        self.pop_priority_waiters(&mut shard.condvars, address, count, on_pop);
    }

    fn pop_priority_waiters(
        &self,
        queues: &mut FastIntMap<u64, InlineWaiters<ThreadId>>,
        address: u64,
        count: i32,
        mut on_pop: impl FnMut(ThreadId),
    ) {
        let Some(queue) = queues.get_mut(&address) else {
            return;
        };
        if queue.is_empty() {
            queues.remove(&address);
            return;
        }
        // Use live dynamic priority for each queued waiter in case PI changed it.
        if count == 1 {
            let mut best_idx = 0usize;
            let mut best_prio = self.slot(queue.get(0)).priority.load(Ordering::Acquire);
            for (i, &wtid) in queue.iter().enumerate().skip(1) {
                let p = self.slot(wtid).priority.load(Ordering::Acquire);
                if p < best_prio {
                    best_prio = p;
                    best_idx = i;
                }
            }
            let woken = queue.remove(best_idx);
            if queue.is_empty() {
                queues.remove(&address);
            }
            on_pop(woken);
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
            let mut drained = queues.remove(&address).unwrap_or_default();
            drained.drain_sorted_by_key(
                |&wtid| usize::from(self.slot(wtid).priority.load(Ordering::Acquire)),
                on_pop,
            );
            return;
        }
        for _ in 0..take {
            let mut best_idx = 0usize;
            let mut best_prio = self.slot(queue.get(0)).priority.load(Ordering::Acquire);
            for (i, &wtid) in queue.iter().enumerate().skip(1) {
                let p = self.slot(wtid).priority.load(Ordering::Acquire);
                if p < best_prio {
                    best_prio = p;
                    best_idx = i;
                }
            }
            on_pop(queue.remove(best_idx));
        }
        if queue.is_empty() {
            queues.remove(&address);
        }
    }

    fn pop_mutex_handoff(
        &self,
        shard: &mut SyncShardState,
        address: u64,
    ) -> (u32, MutexUnlockAction) {
        let Some(lock) = shard.mutexes.get_mut(&address) else {
            return (0, MutexUnlockAction::EMPTY);
        };
        let old_pi_owner = lock.pi_owner;
        let deboost_old_owner = old_pi_owner.filter(|&old| self.may_be_pi_boosted(old));
        if lock.waiters.is_empty() {
            lock.pi_owner = None;
            shard.mutexes.remove(&address);
            if let Some(old) = old_pi_owner {
                self.slot(old).remove_all_for_mutex(address);
            }
            return (
                0,
                MutexUnlockAction {
                    deboost_old_owner,
                    woken: None,
                    wake_gen: 0,
                    more_waiters: false,
                    min_remaining_prio: u8::MAX,
                },
            );
        }

        let best = if lock.waiters.len() == 1 {
            lock.waiters.pop_front().expect("len == 1")
        } else {
            let mut best_idx = 0usize;
            let mut best_prio = self
                .slot(lock.waiters.get(0))
                .priority
                .load(Ordering::Acquire);
            for (i, &wtid) in lock.waiters.iter().enumerate().skip(1) {
                let p = self.slot(wtid).priority.load(Ordering::Acquire);
                if p < best_prio {
                    best_prio = p;
                    best_idx = i;
                }
            }
            lock.waiters.remove(best_idx)
        };

        if let Some(old) = old_pi_owner {
            self.slot(old).remove_all_for_mutex(address);
        }
        // Publish `pending_wake_result` and advance `wake_gen` under the shard
        // BEFORE clearing `wait_state` to `WAIT_STATE_NONE` and dropping the
        // shard, so any racing `try_timeout_for_generation` returns `Some(false)`
        // and any racing `0x1C` caller observes `0` without blocking.
        let best_slot = self.slot(best);
        best_slot.pending_wake_result.store(0, Ordering::Release);
        let wake_gen = self.advance_wake_gen(best);
        best_slot.waiting_owner.store(0, Ordering::Release);
        best_slot
            .wait_state
            .store(WAIT_STATE_NONE, Ordering::Release);

        let more_waiters = !lock.waiters.is_empty();
        let min_remaining_prio = if more_waiters {
            lock.pi_owner = Some(best);
            best_slot.add_held_waiters_batch(address, lock.waiters.iter().copied());
            let mut min_p = u8::MAX;
            for &wtid in lock.waiters.iter() {
                let wslot = self.slot(wtid);
                wslot.waiting_owner.store(best, Ordering::Release);
                min_p = min_p.min(wslot.priority.load(Ordering::Acquire));
            }
            min_p
        } else {
            lock.pi_owner = None;
            shard.mutexes.remove(&address);
            u8::MAX
        };

        let tag = best_slot.user_mutex_tag.load(Ordering::Acquire);
        let word = if more_waiters {
            tag | MUTEX_HAS_LISTENERS_MASK
        } else {
            tag
        };
        (
            word,
            MutexUnlockAction {
                deboost_old_owner,
                woken: Some(best),
                wake_gen,
                more_waiters,
                min_remaining_prio,
            },
        )
    }
}

#[derive(Clone, Copy)]
struct MutexUnlockAction {
    deboost_old_owner: Option<ThreadId>,
    woken: Option<ThreadId>,
    wake_gen: u64,
    more_waiters: bool,
    min_remaining_prio: u8,
}

impl MutexUnlockAction {
    const EMPTY: Self = Self {
        deboost_old_owner: None,
        woken: None,
        wake_gen: 0,
        more_waiters: false,
        min_remaining_prio: u8::MAX,
    };

    const fn needs_kernel(&self) -> bool {
        self.woken.is_some() || self.deboost_old_owner.is_some()
    }

    fn apply_in_kernel(self, kernel: &mut KernelContext, current_tid: Option<ThreadId>) {
        if let Some(next) = self.woken {
            kernel.wake_sharded_waiter_with_gen(next, 0, self.wake_gen);
        }
        if let Some(old) = self.deboost_old_owner {
            if kernel
                .thread(old)
                .is_some_and(|t| t.priority != t.base_priority)
            {
                kernel.update_priority_inheritance_pub(old, current_tid);
            }
        }
        if let Some(next) = self.woken {
            if self.more_waiters
                && kernel
                    .thread(next)
                    .is_some_and(|t| usize::from(self.min_remaining_prio) < t.priority)
            {
                kernel.update_priority_inheritance_pub(next, current_tid);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::{
        ARBITER_BUCKETS, ArbiterWaitOutcome, ArbiterWaitRequest, CondVarWaitRequest,
        KernelSyncHooks, SENTINEL_INFINITE_TIMEOUT_NS, SLOT_CHUNK_SIZE, SLOT_CHUNKS, SyncTable,
        arbiter_bucket_index, boxed_array, invalid_address_code, invalid_enum_value_code,
        invalid_state_code, sync_shard_index, timed_out_code,
    };
    use crate::kernel::{GuestContext, KernelContext, MUTEX_HAS_LISTENERS_MASK};
    use crate::process::KProcessCapabilities;

    struct WordGuest {
        word: u64,
        base: u64,
    }

    impl GuestContext for WordGuest {
        fn read_register(&self, _index: usize) -> u64 {
            0
        }
        fn write_register(&mut self, _index: usize, _value: u64) {}
        fn read_memory(&self, address: u64, len: usize) -> Vec<u8> {
            let bytes = self.word.to_le_bytes();
            let off = usize::try_from(address.saturating_sub(self.base)).unwrap_or(bytes.len());
            let mut out = vec![0u8; len];
            for (i, dst) in out.iter_mut().enumerate() {
                if let Some(&b) = bytes.get(off + i) {
                    *dst = b;
                }
            }
            out
        }
        fn write_memory(&mut self, address: u64, data: &[u8]) {
            let mut bytes = self.word.to_le_bytes();
            let off = usize::try_from(address.saturating_sub(self.base)).unwrap_or(bytes.len());
            for (i, &b) in data.iter().enumerate() {
                if let Some(dst) = bytes.get_mut(off + i) {
                    *dst = b;
                }
            }
            self.word = u64::from_le_bytes(bytes);
        }
    }

    fn new_test_buckets() -> Arc<[AtomicU32; ARBITER_BUCKETS]> {
        Arc::from(boxed_array(|_| AtomicU32::new(0)))
    }

    #[test]
    fn high_thread_ids_do_not_alias_low_slots() {
        let table = SyncTable::new(new_test_buckets(), new_test_buckets());

        let low = 1u32;
        let mid_high = 65_537u32;
        let overflow_base = u32::try_from(SLOT_CHUNKS * SLOT_CHUNK_SIZE).unwrap();
        let overflow_id = overflow_base + 1;
        let max_id = u32::MAX;

        assert_eq!(table.advance_wake_gen(low), 1);
        assert_eq!(table.advance_wake_gen(mid_high), 1);
        assert_eq!(table.advance_wake_gen(overflow_id), 1);
        assert_eq!(table.advance_wake_gen(max_id), 1);

        assert_eq!(table.advance_wake_gen(low), 2);
        assert_eq!(table.advance_wake_gen(mid_high), 2);
        assert_eq!(table.advance_wake_gen(overflow_id), 2);
        assert_eq!(table.advance_wake_gen(max_id), 2);
    }

    #[test]
    fn cached_base_priority_tracks_unpinned_and_hides_pinned() {
        let table = SyncTable::new(new_test_buckets(), new_test_buckets());

        table.sync_thread_priority(7, 30, 44, false);
        assert_eq!(table.cached_base_priority(7), Some(44));

        table.sync_thread_priority(7, 27, 27, true);
        assert_eq!(table.cached_base_priority(7), None);

        table.sync_thread_priority(7, 44, 44, false);
        assert_eq!(table.cached_base_priority(7), Some(44));
    }

    #[test]
    fn waiter_queues_are_compact_thread_id_lists() {
        use super::{InlineWaiters, ShardedMutexLock, ThreadId};

        assert!(std::mem::size_of::<InlineWaiters<ThreadId>>() <= 48);
        assert!(std::mem::size_of::<ShardedMutexLock>() <= 56);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sharded_arbiter_validation_zero_timeout_and_empty_signal_bypass_kernel() {
        struct PanicHooks;
        impl KernelSyncHooks for PanicHooks {
            fn with_kernel(&mut self, _f: impl FnOnce(&mut KernelContext)) {
                panic!("non-blocking arbiter path must not acquire KernelContext");
            }
        }

        let arbiter_buckets = new_test_buckets();
        let table = SyncTable::new(new_test_buckets(), Arc::clone(&arbiter_buckets));
        let addr = 0x2000u64;
        let bucket = arbiter_bucket_index(addr);
        let mut guest = WordGuest {
            word: 5,
            base: addr,
        };
        let mut hooks = PanicHooks;

        // Invalid enum & alignment checks bypass shard + kernel.
        assert_eq!(
            table.arbiter_wait(
                &mut guest,
                &mut hooks,
                1,
                ArbiterWaitRequest {
                    address: addr,
                    arb_type: 4,
                    raw_value: 5,
                    timeout: -1,
                },
            ),
            ArbiterWaitOutcome {
                result_x0: u64::from(invalid_enum_value_code()),
                blocked: false,
                wait_gen: 0,
            }
        );
        assert_eq!(
            table.arbiter_wait(
                &mut guest,
                &mut hooks,
                1,
                ArbiterWaitRequest {
                    address: addr + 2,
                    arb_type: 2,
                    raw_value: 5,
                    timeout: -1,
                },
            ),
            ArbiterWaitOutcome {
                result_x0: u64::from(invalid_address_code()),
                blocked: false,
                wait_gen: 0,
            }
        );
        assert_eq!(
            table.arbiter_wait(
                &mut guest,
                &mut hooks,
                1,
                ArbiterWaitRequest {
                    address: addr + 4,
                    arb_type: 3,
                    raw_value: 5,
                    timeout: -1,
                },
            ),
            ArbiterWaitOutcome {
                result_x0: u64::from(invalid_address_code()),
                blocked: false,
                wait_gen: 0,
            }
        );

        // Predicate mismatch returns `INVALID_STATE` and leaves `*addr` untouched.
        assert_eq!(
            table.arbiter_wait(
                &mut guest,
                &mut hooks,
                1,
                ArbiterWaitRequest {
                    address: addr,
                    arb_type: 1,
                    raw_value: 5,
                    timeout: -1,
                },
            ),
            ArbiterWaitOutcome {
                result_x0: u64::from(invalid_state_code()),
                blocked: false,
                wait_gen: 0,
            }
        );
        assert_eq!(guest.word, 5);
        assert_eq!(arbiter_buckets[bucket].load(Ordering::Acquire), 0);

        // `timeout == 0` with `DecrementAndWaitIfLessThan` keeps the decrement
        // and returns `TIMED_OUT` with zero kernel locks and zero bucket leak.
        assert_eq!(
            table.arbiter_wait(
                &mut guest,
                &mut hooks,
                1,
                ArbiterWaitRequest {
                    address: addr,
                    arb_type: 1,
                    raw_value: 10,
                    timeout: 0,
                },
            ),
            ArbiterWaitOutcome {
                result_x0: u64::from(timed_out_code()),
                blocked: false,
                wait_gen: 0,
            }
        );
        assert_eq!(guest.word, 4);
        assert_eq!(arbiter_buckets[bucket].load(Ordering::Acquire), 0);

        // Signal with zero waiters bypasses `KernelContext` completely.
        assert_eq!(
            table.arbiter_signal(&mut guest, &mut hooks, addr + 2, 0, 0, 1),
            u64::from(invalid_address_code())
        );
        assert_eq!(
            table.arbiter_signal(&mut guest, &mut hooks, addr, 3, 0, 1),
            u64::from(invalid_enum_value_code())
        );
        assert_eq!(
            table.arbiter_signal(&mut guest, &mut hooks, addr, 0, 0, 1),
            0
        );
        // `SignalAndModifyIfEqual` with 0 waiters increments `*addr` by +1.
        assert_eq!(
            table.arbiter_signal(&mut guest, &mut hooks, addr, 2, 4, 1),
            0
        );
        assert_eq!(guest.word, 5);
        // `SignalAndIncrementIfEqual` with wrong value returns `INVALID_STATE`.
        assert_eq!(
            table.arbiter_signal(&mut guest, &mut hooks, addr, 1, 99, 1),
            u64::from(invalid_state_code())
        );
        assert_eq!(guest.word, 5);
    }

    #[test]
    fn arbitrate_lock_holds_shard_and_catches_stale_mirrored_priority_pi() {
        struct ShardCheckHooks<'a> {
            kernel: &'a mut KernelContext,
            table: &'a SyncTable,
            shard_idx: usize,
            saw_shard_locked: bool,
        }
        impl KernelSyncHooks for ShardCheckHooks<'_> {
            fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
                self.saw_shard_locked =
                    self.table.shards[self.shard_idx].inner.try_lock().is_none();
                f(self.kernel);
            }
        }

        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process(1, "pi_test", KProcessCapabilities::default())
            .unwrap();
        let owner = kernel.create_thread(pid, "owner", 0, 0, 0, 40, 0);
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 20, 1);
        kernel.start_thread(owner);
        kernel.start_thread(waiter);

        let owner_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, owner)
                .unwrap()
                .to_ne_bytes(),
        );
        let waiter_tag = u32::from_ne_bytes(
            kernel
                .generate_thread_handle(pid, waiter)
                .unwrap()
                .to_ne_bytes(),
        );
        let sync_table = kernel.sync_table();
        // Simulate a stale mirrored waiter priority (`44 >= 40`) racing with a
        // concurrent priority raise (`20 < 40`) in `KernelContext`.
        sync_table.sync_thread_priority(waiter, 44, 44, false);

        let mutex_addr = 0x1000u64;
        let shard_idx = sync_shard_index(mutex_addr);
        let guest = WordGuest {
            word: u64::from(owner_tag | MUTEX_HAS_LISTENERS_MASK),
            base: mutex_addr,
        };
        let mut hooks = ShardCheckHooks {
            kernel: &mut kernel,
            table: &sync_table,
            shard_idx,
            saw_shard_locked: false,
        };
        let blocked = sync_table.arbitrate_lock(
            &guest, &mut hooks, waiter, owner_tag, mutex_addr, waiter_tag,
        );
        let saw_shard_locked = hooks.saw_shard_locked;
        assert!(blocked);
        assert!(
            saw_shard_locked,
            "arbitrate_lock must hold SyncShard across KernelContext"
        );
        assert!(sync_table.shards[shard_idx].inner.try_lock().is_some());
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(kernel.thread(owner).unwrap().priority, 20);
        assert_eq!(sync_table.slot(owner).priority.load(Ordering::Acquire), 20);
    }

    #[test]
    fn sentinel_infinite_timeout_clears_wait_has_timeout() {
        struct SimpleHooks<'a>(&'a mut KernelContext);
        impl KernelSyncHooks for SimpleHooks<'_> {
            fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
                f(self.0);
            }
        }

        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process(1, "timeout_test", KProcessCapabilities::default())
            .unwrap();
        let cv_sentinel = kernel.create_thread(pid, "cv_sentinel", 0, 0, 0, 44, 0);
        let cv_i64_max = kernel.create_thread(pid, "cv_i64_max", 0, 0, 0, 44, 0);
        let cv_finite = kernel.create_thread(pid, "cv_finite", 0, 0, 0, 44, 0);
        let arb_sentinel = kernel.create_thread(pid, "arb_sentinel", 0, 0, 0, 44, 1);
        let arb_finite = kernel.create_thread(pid, "arb_finite", 0, 0, 0, 44, 1);
        for tid in [cv_sentinel, cv_i64_max, cv_finite, arb_sentinel, arb_finite] {
            kernel.start_thread(tid);
        }

        let sync_table = kernel.sync_table();
        let mut guest = WordGuest {
            word: 0,
            base: 0x3000,
        };
        for (tid, timeout, expected) in [
            (cv_sentinel, SENTINEL_INFINITE_TIMEOUT_NS, false),
            (cv_i64_max, i64::MAX, false),
            (cv_finite, SENTINEL_INFINITE_TIMEOUT_NS - 1, true),
        ] {
            let mut hooks = SimpleHooks(&mut kernel);
            let out = sync_table.condvar_wait(
                &mut guest,
                &mut hooks,
                tid,
                CondVarWaitRequest {
                    mutex: 0x3000,
                    cond_var: 0x3004,
                    tag: tid,
                    timeout,
                },
            );
            assert!(out.blocked);
            assert_eq!(
                sync_table
                    .slot(tid)
                    .wait_has_timeout
                    .load(Ordering::Acquire),
                expected
            );
            assert_eq!(kernel.thread(tid).unwrap().wait_has_timeout, expected);
        }

        guest = WordGuest {
            word: 7,
            base: 0x4000,
        };
        for (tid, timeout, expected) in [
            (arb_sentinel, SENTINEL_INFINITE_TIMEOUT_NS, false),
            (arb_finite, SENTINEL_INFINITE_TIMEOUT_NS - 1, true),
        ] {
            let mut hooks = SimpleHooks(&mut kernel);
            let out = sync_table.arbiter_wait(
                &mut guest,
                &mut hooks,
                tid,
                ArbiterWaitRequest {
                    address: 0x4000,
                    arb_type: 2,
                    raw_value: 7,
                    timeout,
                },
            );
            assert!(out.blocked);
            assert_eq!(
                sync_table
                    .slot(tid)
                    .wait_has_timeout
                    .load(Ordering::Acquire),
                expected
            );
            assert_eq!(kernel.thread(tid).unwrap().wait_has_timeout, expected);
        }
    }
}
