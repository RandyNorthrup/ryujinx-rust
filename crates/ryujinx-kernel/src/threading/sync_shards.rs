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
//! Contended mutex blocks (`0x1A`) that need priority inheritance (or old-owner
//! deboost) and `0x1D` held-mutex PI boosts hold their owning shard guard across
//! `hooks.with_kernel(...)` so `0x1B` observes the boosted priority atomically.
//! Unboosted `0x1A`, `0x1C` (`condvar_wait`), and `0x34` (`arbiter_wait`)
//! publish `BS_PRE_BLOCK` in `ThreadSyncSlot::block_state`, drop their
//! `SyncShard` guard(s), and run a bounded adaptive pre-kernel spin before
//! committing `BS_PRE_BLOCK -> BS_IN_KERNEL` and calling `hooks.with_kernel`.
//! Wakers (`0x1B`, `0x1D` free-mutex wakes, `0x35`, and sharded timeouts)
//! publish `pending_wake_result`, advance `wake_gen`, clear `wait_state`, write
//! any guest lock word, and attempt `CAS(BS_PRE_BLOCK -> BS_WOKEN_PRE)` under
//! the shard: when the CAS succeeds, BOTH waiter and waker bypass
//! `KernelContext`, `park()`/`unpark()`, and `KTimeManager` completely. For
//! unboosted `0x1A` waiters that do commit to `BS_IN_KERNEL`, an authoritative
//! `KernelContext` PI check paired via Dekker `fence(SeqCst)` with
//! `pop_mutex_handoff`'s `may_be_pi_boosted` closes all stale-priority and
//! concurrent-unlock races without holding the shard across `KernelContext`.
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

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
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

/// Wait-handshake tag width and tags packed in the low 3 bits of
/// `ThreadSyncSlot::block_state` as `(wait_gen << 3) | tag` (61-bit `wait_gen`):
/// - `BS_PRE_BLOCK`: waiter is queued in a shard and has not yet parked or
///   committed to entering `KernelContext`.
/// - `BS_IN_KERNEL`: waiter has committed to entering `KernelContext` (waker
///   must wake it through `KernelContext`).
/// - `BS_WOKEN_PRE`: waker won the pre-kernel handoff lock-free (waiter skips
///   `KernelContext`, `park()`, and `KTimeManager`).
/// - `BS_PARKED_SHARD`: waiter lent its virtual `CoreSlot` and parked directly
///   on its OS thread outside `KernelContext` (zero `kernel.lock()`, zero
///   scheduler dequeue).
/// - `BS_WOKEN_SHARD`: waker transitioned `BS_PARKED_SHARD -> BS_WOKEN_SHARD`
///   lock-free and directly unparked the waiter's OS thread without acquiring
///   `KernelContext`.
const BS_TAG_BITS: u32 = 3;
const BS_TAG_MASK: u64 = (1u64 << BS_TAG_BITS) - 1;
const BS_PRE_BLOCK: u64 = 0;
const BS_IN_KERNEL: u64 = 1;
const BS_WOKEN_PRE: u64 = 2;
const BS_PARKED_SHARD: u64 = 3;
const BS_WOKEN_SHARD: u64 = 4;

/// Option flags for `ThreadSyncSlot::try_finish_pre_kernel_wait`.
const WAIT_OPT_ALLOW_SPIN: u8 = 1 << 0;
const WAIT_OPT_CONDVAR: u8 = 1 << 1;
const WAIT_OPT_SHARD_PARK: u8 = 1 << 2;
const WAIT_OPT_HAS_TIMEOUT: u8 = 1 << 3;

/// Inline `(address, value)` entries stored per shard map before spilling to a
/// boxed [`FastIntMap`].
const SMALL_ADDR_MAP_CAP: usize = 4;

#[inline]
const fn pack_block_state(wait_gen: u64, tag: u64) -> u64 {
    (wait_gen << BS_TAG_BITS) | (tag & BS_TAG_MASK)
}

#[inline]
#[allow(clippy::cast_lossless)]
const fn pack_priorities(priority: u8, base_priority: u8) -> u16 {
    ((base_priority as u16) << 8) | (priority as u16)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn unpack_priorities(packed: u16) -> (u8, u8) {
    (packed as u8, (packed >> 8) as u8)
}

/// Outcome of a waker's lock-free [`ThreadSyncSlot::try_wake_fast`] attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastWake {
    /// Waiter was in `BS_PRE_BLOCK` and transitioned to `BS_WOKEN_PRE` (zero
    /// `KernelContext`, zero OS unpark).
    PreKernel,
    /// Waiter was directly shard-parked (`BS_PARKED_SHARD`) and transitioned to
    /// `BS_WOKEN_SHARD` (zero `KernelContext`; caller must unpark `wtid` after
    /// dropping the `SyncShard`).
    ShardParked,
    /// Waiter committed `BS_IN_KERNEL` and must be woken via `KernelContext`.
    NeedKernel,
}

/// Result returned by [`KernelSyncHooks::try_direct_shard_park`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardParkOutcome {
    /// Direct shard-park was ineligible or aborted before entering
    /// `BS_PARKED_SHARD`; caller should fall through to `BS_IN_KERNEL`.
    Fallthrough,
    /// A concurrent waker completed the wait via `BS_PRE_BLOCK -> BS_WOKEN_PRE`
    /// or `BS_PARKED_SHARD -> BS_WOKEN_SHARD`; caller returns
    /// `pending_wake_result` directly to guest userspace with zero kernel locks.
    Woken,
    /// Waiter entered `BS_PARKED_SHARD` and was evicted via
    /// [`ShardParkSlot::try_evict_to_kernel`] (`BS_PARKED_SHARD -> BS_IN_KERNEL`);
    /// caller proceeds to `KernelContext` without re-attempting
    /// `BS_PRE_BLOCK -> BS_IN_KERNEL`.
    Evicted,
}

/// Safe handle passed to [`KernelSyncHooks::try_direct_shard_park`].
///
/// Enables `SeqCst` Dekker `BS_PRE_BLOCK -> BS_PARKED_SHARD` transitions, wake
/// detection, PI re-validation, and `BS_PARKED_SHARD -> BS_IN_KERNEL` eviction
/// without exposing internal `ThreadSyncSlot` fields.
pub struct ShardParkSlot<'a> {
    table: &'a SyncTable,
    slot: &'a ThreadSyncSlot,
    tid: ThreadId,
    wait_gen: u64,
    has_timeout: bool,
}

impl ShardParkSlot<'_> {
    /// Monotonic wait generation allocated for this wait (used to arm
    /// `KTimeManager` when [`Self::has_timeout`] is `true`).
    #[inline]
    #[must_use]
    pub const fn wait_gen(&self) -> u64 {
        self.wait_gen
    }

    /// `true` iff this wait has a finite timeout needing `KTimeManager`.
    #[inline]
    #[must_use]
    pub const fn has_timeout(&self) -> bool {
        self.has_timeout
    }

    /// Returns `true` iff `tid`'s `wake_gen` still equals [`Self::wait_gen`].
    #[inline]
    #[must_use]
    pub fn is_wait_gen_live(&self) -> bool {
        self.table.current_wake_gen(self.tid) == self.wait_gen
    }

    /// Re-verifies with `SeqCst` ordering that any mutex owner this thread
    /// awaits still has `waiter_prio >= owner_prio` and is not preemption-pinned
    /// (`base_priority != u8::MAX`). Always `true` when not waiting on a mutex.
    ///
    /// Pairs via `SeqCst` with `svcSetThreadPriority`'s `sync_thread_priority`
    /// (`SeqCst`) + `shard_parked.load(SeqCst)` so a concurrent priority raise
    /// never leaves an unboosted mutex owner un-propagated.
    #[inline]
    #[must_use]
    pub fn pi_still_unboosted_seqcst(&self) -> bool {
        let owner_tid = self.slot.waiting_owner.load(Ordering::SeqCst);
        if owner_tid == 0 {
            return true;
        }
        let (waiter_prio, _) = self.slot.load_priorities(Ordering::SeqCst);
        let (owner_prio, owner_base) = self.table.slot(owner_tid).load_priorities(Ordering::SeqCst);
        waiter_prio >= owner_prio && owner_base != u8::MAX
    }

    /// Atomically transitions `block_state` from `(wait_gen, BS_PRE_BLOCK)` to
    /// `(wait_gen, BS_PARKED_SHARD)` (`SeqCst`/`SeqCst`).
    ///
    /// # Errors
    ///
    /// Returns `Err(true)` iff a concurrent waker already won
    /// `BS_PRE_BLOCK -> BS_WOKEN_PRE`, or `Err(false)` otherwise.
    #[inline]
    pub fn try_enter_parked(&self) -> Result<(), bool> {
        let pre = pack_block_state(self.wait_gen, BS_PRE_BLOCK);
        let parked = pack_block_state(self.wait_gen, BS_PARKED_SHARD);
        let woken_pre = pack_block_state(self.wait_gen, BS_WOKEN_PRE);
        match self.slot.block_state.compare_exchange(
            pre,
            parked,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(_) => Ok(()),
            Err(observed) => Err(observed == woken_pre),
        }
    }

    /// Returns `true` iff `block_state` is still `(wait_gen, BS_PARKED_SHARD)`
    /// (`SeqCst` load for the park-loop Dekker barrier).
    #[inline]
    #[must_use]
    pub fn is_still_parked_seqcst(&self) -> bool {
        self.slot.block_state.load(Ordering::SeqCst)
            == pack_block_state(self.wait_gen, BS_PARKED_SHARD)
    }

    /// Attempts to evict this wait from `(wait_gen, BS_PARKED_SHARD)` to
    /// `(wait_gen, BS_IN_KERNEL)` (`SeqCst`/`SeqCst`).
    ///
    /// Returns `true` iff eviction won (caller must commit the wait in
    /// `KernelContext`), or `false` iff a concurrent waker already won
    /// `BS_PARKED_SHARD -> BS_WOKEN_SHARD` (caller returns as woken).
    #[inline]
    #[must_use]
    pub fn try_evict_to_kernel(&self) -> bool {
        let parked = pack_block_state(self.wait_gen, BS_PARKED_SHARD);
        let in_kernel = pack_block_state(self.wait_gen, BS_IN_KERNEL);
        self.slot
            .block_state
            .compare_exchange(parked, in_kernel, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }
}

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

/// Callback hook for sharded `0x1A..0x1D` and `0x34..0x35` scheduler, PI, and
/// pre-kernel handoff operations.
///
/// Invoked by [`SyncTable`] only when an operation needs [`KernelContext`]
/// access (strict lock order: `SyncShard[lo] -> SyncShard[hi] ->
/// KernelContext`) or bounded pre-kernel spin hints.
pub trait KernelSyncHooks {
    /// Execute `f` with exclusive access to [`KernelContext`].
    fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext));

    /// Maximum bounded pre-kernel `spin_loop` iterations before committing
    /// `BS_PRE_BLOCK -> BS_IN_KERNEL` and acquiring [`KernelContext`].
    /// Returns `0` when pre-kernel spinning should be skipped.
    #[inline]
    fn pre_kernel_spin_iters(&self) -> u32 {
        0
    }

    /// Extra pre-kernel `spin_loop` iterations granted once when a
    /// `WAIT_STATE_CONDVAR` waiter observes `wait_state` transition to
    /// `WAIT_STATE_TRANSIT` or `WAIT_STATE_CONDVAR_MUTEX` (proving `0x1D`
    /// already transferred it onto the mutex and an `0x1B` handoff is
    /// imminent).
    #[inline]
    fn pre_kernel_transit_bonus_iters(&self) -> u32 {
        0
    }

    /// Returns `true` if pre-kernel spinning should abort immediately (e.g.,
    /// the calling thread was deselected/preempted or the process is stopping).
    #[inline]
    fn should_abort_pre_kernel_spin(&self) -> bool {
        false
    }

    /// Notifies the caller that a wait won the lock-free
    /// `BS_PRE_BLOCK -> BS_WOKEN_PRE` handoff so adaptive short-park heuristics
    /// stay armed.
    #[inline]
    fn on_pre_kernel_wake(&mut self) {}

    /// Notifies the caller that a non-empty pre-kernel spin exhausted its
    /// budget and committed `BS_IN_KERNEL`, allowing adaptive spin-credit
    /// decay on oversubscribed hosts.
    #[inline]
    fn on_pre_kernel_spin_miss(&mut self) {}

    /// Directly unparks a sharded waiter woken via
    /// `BS_PARKED_SHARD -> BS_WOKEN_SHARD` without acquiring [`KernelContext`].
    ///
    /// Always invoked strictly AFTER all `SyncShard` guards have been dropped.
    #[inline]
    fn unpark_shard_waiter(&mut self, _tid: ThreadId) {}

    /// Attempts to lend the calling thread's virtual core and park directly in
    /// `BS_PARKED_SHARD` (zero `KernelContext`, zero scheduler dequeue) before
    /// falling back to `BS_IN_KERNEL`.
    #[inline]
    fn try_direct_shard_park(&mut self, _park: &ShardParkSlot<'_>) -> ShardParkOutcome {
        ShardParkOutcome::Fallthrough
    }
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

impl CondVarWaitOutcome {
    #[inline]
    const fn unblocked(result_x0: u64) -> Self {
        Self {
            result_x0,
            blocked: false,
            wait_gen: 0,
        }
    }
}

/// Result of a sharded `svcArbitrateLock` (`0x1A`) call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MutexWaitOutcome {
    /// Raw Horizon `Result` code to write to `X0` (`0` when blocked or when the
    /// owner changed meanwhile, `INVALID_ADDRESS` / `INVALID_MEM_STATE` on
    /// unaligned / unmapped addresses, `INVALID_HANDLE` when the owner handle does
    /// not name a thread).
    pub result_x0: u64,
    /// `true` iff the calling thread was blocked and must park until woken.
    pub blocked: bool,
}

impl MutexWaitOutcome {
    #[inline]
    const fn new(result: u32, blocked: bool) -> Self {
        Self {
            result_x0: result as u64,
            blocked,
        }
    }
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
    /// Packed `(priority: u8, base_priority: u8)` mirrored atomically from
    /// `KThread` (`low byte = priority`, `high byte = base_priority`, `u8::MAX`
    /// if preemption-pinned). Eliminates torn `(priority, base_priority)` reads.
    priorities: AtomicU16,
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
    /// Wait handshake word packed as `(wait_gen << 3) | BS_*`.
    block_state: AtomicU64,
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
            priorities: AtomicU16::new(pack_priorities(44, 44)),
            wait_state: AtomicU8::new(WAIT_STATE_NONE),
            wait_has_timeout: AtomicBool::new(false),
            user_mutex_tag: AtomicU32::new(0),
            waiting_owner: AtomicU32::new(0),
            pending_wake_result: AtomicU32::new(0),
            inline_ctrl: AtomicU32::new(0),
            inline_tid: AtomicU32::new(0),
            overflow_count: AtomicU32::new(0),
            wake_gen: AtomicU64::new(0),
            block_state: AtomicU64::new(BS_IN_KERNEL),
            wait_addr: AtomicU64::new(0),
            wait_mutex_addr: AtomicU64::new(0),
            inline_addr: AtomicU64::new(u64::MAX),
            held_mutex_waiters: Mutex::new(InlineWaiters::new()),
        }
    }

    #[inline]
    fn load_priorities(&self, order: Ordering) -> (u8, u8) {
        unpack_priorities(self.priorities.load(order))
    }

    #[inline]
    fn priority_acquire(&self) -> u8 {
        self.load_priorities(Ordering::Acquire).0
    }

    #[inline]
    fn base_priority_acquire(&self) -> u8 {
        self.load_priorities(Ordering::Acquire).1
    }

    fn lock_held(&self) -> MutexGuard<'_, InlineWaiters<HeldWaiter>> {
        self.held_mutex_waiters.lock()
    }

    /// Attempts to claim the waiter's lock-free wake handoff for `prev_gen`:
    /// - `BS_PRE_BLOCK -> BS_WOKEN_PRE` (`FastWake::PreKernel`)
    /// - `BS_PARKED_SHARD -> BS_WOKEN_SHARD` (`FastWake::ShardParked`)
    /// - Otherwise (`FastWake::NeedKernel`)
    ///
    /// Caller MUST have already published `pending_wake_result`, cleared
    /// `wait_state` / `waiting_owner`, written any guest lock word, and
    /// advanced `wake_gen` strictly BEFORE invoking this.
    #[inline]
    fn try_wake_fast(&self, prev_gen: u64) -> FastWake {
        let pre = pack_block_state(prev_gen, BS_PRE_BLOCK);
        let woken_pre = pack_block_state(prev_gen, BS_WOKEN_PRE);
        let parked_shard = pack_block_state(prev_gen, BS_PARKED_SHARD);
        let woken_shard = pack_block_state(prev_gen, BS_WOKEN_SHARD);
        let mut cur = self.block_state.load(Ordering::Acquire);
        loop {
            if cur == pre {
                match self.block_state.compare_exchange_weak(
                    pre,
                    woken_pre,
                    Ordering::SeqCst,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return FastWake::PreKernel,
                    Err(next) => cur = next,
                }
            } else if cur == parked_shard {
                match self.block_state.compare_exchange_weak(
                    parked_shard,
                    woken_shard,
                    Ordering::SeqCst,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return FastWake::ShardParked,
                    Err(next) => cur = next,
                }
            } else {
                return FastWake::NeedKernel;
            }
        }
    }

    /// Runs a bounded adaptive pre-kernel spin (zero locks held), optionally
    /// attempts direct shard-park (`BS_PARKED_SHARD`), and commits
    /// `BS_PRE_BLOCK -> BS_IN_KERNEL` when falling through to `KernelContext`.
    /// Returns `Some(result)` iff a concurrent waker won `BS_WOKEN_PRE` or
    /// `BS_WOKEN_SHARD`, or `None` once `BS_IN_KERNEL` is committed and the
    /// caller must block in `KernelContext`.
    ///
    /// When `WAIT_OPT_CONDVAR` is set and `wait_state` transitions to
    /// `WAIT_STATE_TRANSIT` or `WAIT_STATE_CONDVAR_MUTEX` during the spin,
    /// extends the remaining spin budget once by
    /// [`KernelSyncHooks::pre_kernel_transit_bonus_iters`] so an imminent
    /// `0x1B` handoff completes lock-free.
    fn try_finish_pre_kernel_wait<H: KernelSyncHooks>(
        &self,
        table: &SyncTable,
        hooks: &mut H,
        tid: ThreadId,
        wait_gen: u64,
        opts: u8,
    ) -> Option<u32> {
        let allow_spin = (opts & WAIT_OPT_ALLOW_SPIN) != 0;
        let entered_condvar = (opts & WAIT_OPT_CONDVAR) != 0;
        let allow_shard_park = (opts & WAIT_OPT_SHARD_PARK) != 0;
        let has_timeout = (opts & WAIT_OPT_HAS_TIMEOUT) != 0;

        let pre = pack_block_state(wait_gen, BS_PRE_BLOCK);
        let in_kernel = pack_block_state(wait_gen, BS_IN_KERNEL);
        let woken_pre = pack_block_state(wait_gen, BS_WOKEN_PRE);

        if self.block_state.load(Ordering::Acquire) == woken_pre {
            hooks.on_pre_kernel_wake();
            return Some(self.pending_wake_result.load(Ordering::Acquire));
        }

        let mut spun = false;
        if allow_spin {
            let mut remaining = hooks.pre_kernel_spin_iters();
            let mut granted_transit_bonus = false;
            if entered_condvar && remaining == 0 {
                let state = self.wait_state.load(Ordering::Relaxed);
                if state == WAIT_STATE_TRANSIT || state == WAIT_STATE_CONDVAR_MUTEX {
                    granted_transit_bonus = true;
                    remaining = hooks.pre_kernel_transit_bonus_iters();
                }
            }
            if remaining > 0 {
                spun = true;
                while remaining > 0 {
                    remaining -= 1;
                    std::hint::spin_loop();
                    if self.block_state.load(Ordering::Acquire) == woken_pre {
                        hooks.on_pre_kernel_wake();
                        return Some(self.pending_wake_result.load(Ordering::Acquire));
                    }
                    if hooks.should_abort_pre_kernel_spin() {
                        break;
                    }
                    if entered_condvar && !granted_transit_bonus {
                        let state = self.wait_state.load(Ordering::Relaxed);
                        if state == WAIT_STATE_TRANSIT || state == WAIT_STATE_CONDVAR_MUTEX {
                            granted_transit_bonus = true;
                            remaining =
                                remaining.saturating_add(hooks.pre_kernel_transit_bonus_iters());
                        }
                    }
                }
            }
        }

        if allow_shard_park {
            let park_slot = ShardParkSlot {
                table,
                slot: self,
                tid,
                wait_gen,
                has_timeout,
            };
            match hooks.try_direct_shard_park(&park_slot) {
                ShardParkOutcome::Woken => {
                    return Some(self.pending_wake_result.load(Ordering::Acquire));
                }
                ShardParkOutcome::Evicted => {
                    if spun {
                        hooks.on_pre_kernel_spin_miss();
                    }
                    return None;
                }
                ShardParkOutcome::Fallthrough => {}
            }
        }

        if self
            .block_state
            .compare_exchange(pre, in_kernel, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            if spun {
                hooks.on_pre_kernel_spin_miss();
            }
            None
        } else {
            hooks.on_pre_kernel_wake();
            Some(self.pending_wake_result.load(Ordering::Acquire))
        }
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

/// 100%-safe 4-entry inline map keyed by guest address (`u64`) backed by an
/// optional boxed [`FastIntMap`] overflow.
///
/// Over 95% of active shards hold `<= 4` live addresses per table, avoiding
/// `SwissTable` hashing and tombstone churn on hot `0x1A..0x35` paths.
///
/// Invariant: no key appears in both `inline[..len]` and `overflow`.
struct SmallAddrMap<V> {
    inline: [(u64, V); SMALL_ADDR_MAP_CAP],
    len: u8,
    overflow: Option<Box<FastIntMap<u64, V>>>,
}

impl<V: Default> Default for SmallAddrMap<V> {
    fn default() -> Self {
        Self {
            inline: std::array::from_fn(|_| (0, V::default())),
            len: 0,
            overflow: None,
        }
    }
}

impl<V: Default> SmallAddrMap<V> {
    #[inline]
    fn get(&self, key: u64) -> Option<&V> {
        let len = usize::from(self.len);
        for (k, v) in &self.inline[..len] {
            if *k == key {
                return Some(v);
            }
        }
        self.overflow.as_deref().and_then(|m| m.get(&key))
    }

    #[inline]
    fn get_mut(&mut self, key: u64) -> Option<&mut V> {
        let len = usize::from(self.len);
        for (k, v) in &mut self.inline[..len] {
            if *k == key {
                return Some(v);
            }
        }
        self.overflow.as_deref_mut().and_then(|m| m.get_mut(&key))
    }

    fn get_or_insert_default(&mut self, key: u64) -> &mut V {
        let len = usize::from(self.len);
        if let Some(pos) = self.inline[..len].iter().position(|(k, _)| *k == key) {
            return &mut self.inline[pos].1;
        }
        if self
            .overflow
            .as_deref()
            .is_some_and(|m| m.contains_key(&key))
        {
            return self
                .overflow
                .as_deref_mut()
                .and_then(|m| m.get_mut(&key))
                .expect("key present in overflow");
        }
        if len < SMALL_ADDR_MAP_CAP {
            self.inline[len] = (key, V::default());
            self.len += 1;
            return &mut self.inline[len].1;
        }
        self.overflow
            .get_or_insert_with(Box::default)
            .entry(key)
            .or_default()
    }

    fn remove(&mut self, key: u64) -> Option<V> {
        let len = usize::from(self.len);
        if let Some(pos) = self.inline[..len].iter().position(|(k, _)| *k == key) {
            let last = len - 1;
            let removed = if pos == last {
                std::mem::take(&mut self.inline[last].1)
            } else {
                let moved = std::mem::take(&mut self.inline[last]);
                std::mem::replace(&mut self.inline[pos], moved).1
            };
            self.inline[last].0 = 0;
            self.len -= 1;
            return Some(removed);
        }
        self.overflow.as_deref_mut().and_then(|m| m.remove(&key))
    }
}

#[derive(Default)]
struct SyncShardState {
    mutexes: SmallAddrMap<ShardedMutexLock>,
    condvars: SmallAddrMap<InlineWaiters<ThreadId>>,
    arbiters: SmallAddrMap<InlineWaiters<ThreadId>>,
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

const fn invalid_mem_state_code() -> u32 {
    u32::from_ne_bytes(
        ryujinx_horizon_common::kernel_result::INVALID_MEM_STATE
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
///
/// Uses `SeqCst` guest loads (`atomic_load_u32_seqcst` / `atomic_load_u64_seqcst`)
/// so the preceding `arbiter_bucket_counts[bucket].fetch_add(1, SeqCst)` +
/// guest load directly form a C++20/Rust `SeqCst` Dekker pair with lock-free
/// `svcSignalToAddress` (`store -> fence(SeqCst) -> bucket.load(SeqCst)`) with
/// zero redundant `MFENCE`/`DMB ISH`.
fn eval_arbiter_condition<G: GuestContext>(
    guest: &mut G,
    address: u64,
    arb_type: u32,
    raw_value: u64,
) -> bool {
    if arb_type == 3 {
        let current = guest.atomic_load_u64_seqcst(address).unwrap_or(0);
        return current == raw_value;
    }
    #[allow(clippy::cast_possible_truncation)]
    let value = i32::from_ne_bytes((raw_value as u32).to_ne_bytes());
    let current = if arb_type == 1 {
        // Horizon OS / Mesosphere `DecrementIfLessThan`: atomically decrement
        // `*address` ONLY when `cur < value`, returning the pre-decrement
        // value. When `cur >= value`, leave `*address` untouched.
        loop {
            let raw = guest.atomic_load_u32_seqcst(address).unwrap_or(0);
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
        let raw = guest.atomic_load_u32_seqcst(address).unwrap_or(0);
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
        let (prio, base) = self.slot(tid).load_priorities(Ordering::SeqCst);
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
                std::sync::atomic::fence(Ordering::SeqCst);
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
        slot.priorities
            .store(pack_priorities(p, bp), Ordering::SeqCst);
    }

    /// Returns `tid`'s cached unpinned base priority (`0..PRIORITIES_COUNT`),
    /// or `None` if `tid` is preemption-pinned (`u8::MAX`).
    #[inline]
    #[must_use]
    pub fn cached_base_priority(&self, tid: ThreadId) -> Option<u8> {
        let bp = self.slot(tid).base_priority_acquire();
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

    /// [`mutex_wait`](Self::mutex_wait) for callers that report success to the
    /// guest in any case: a rejected wait makes it retry instead of parking it
    /// forever. Returns `true` if `tid` was blocked.
    pub fn arbitrate_lock<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &G,
        hooks: &mut H,
        tid: ThreadId,
        owner_handle: u32,
        address: u64,
        requester_tag: u32,
    ) -> bool {
        static REJECTED: AtomicU64 = AtomicU64::new(0);

        let outcome = self.mutex_wait(guest, hooks, tid, owner_handle, address, requester_tag);
        if outcome.result_x0 != 0 {
            let rejected = REJECTED.fetch_add(1, Ordering::Relaxed) + 1;
            if rejected.is_power_of_two() {
                tracing::warn!(
                    tid,
                    owner_handle,
                    address,
                    result = outcome.result_x0,
                    rejected,
                    "ArbitrateLock: invalid wait ignored"
                );
            }
        }
        outcome.blocked
    }

    /// Sharded `svcArbitrateLock` (`0x1A`): checks `*address` under the address's
    /// shard lock and only acquires `KernelContext` when the thread must block.
    ///
    /// Holds `SyncShard` across `hooks.with_kernel` ONLY when mirrored
    /// priorities indicate a PI boost or an old PI owner needs deboosting.
    /// Unboosted locks publish `BS_PRE_BLOCK`, drop `SyncShard` before
    /// pre-kernel spinning and `KernelContext`, and pair an authoritative
    /// `KernelContext` PI check with `pop_mutex_handoff` via a Dekker
    /// `fence(SeqCst)` so stale mirrored priorities and concurrent unlocks
    /// never lose a boost or leave an unlocked owner permanently boosted.
    pub fn mutex_wait<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &G,
        hooks: &mut H,
        tid: ThreadId,
        owner_handle: u32,
        address: u64,
        requester_tag: u32,
    ) -> MutexWaitOutcome {
        if (address & 3) != 0 {
            return MutexWaitOutcome::new(invalid_address_code(), false);
        }
        let slot = self.slot(tid);
        slot.user_mutex_tag.store(requester_tag, Ordering::Release);

        let shard_idx = sync_shard_index(address);
        let mut shard = self.shards[shard_idx].lock();
        let Some(mutex_value) = guest.atomic_load_u32(address) else {
            drop(shard);
            return MutexWaitOutcome::new(invalid_mem_state_code(), false);
        };
        if mutex_value != (owner_handle | MUTEX_HAS_LISTENERS_MASK) {
            drop(shard);
            return MutexWaitOutcome::new(0, false);
        }

        // Nobody would ever unlock the mutex of a closed handle.
        let Some(owner) = self.resolve_thread_handle(owner_handle) else {
            drop(shard);
            return MutexWaitOutcome::new(invalid_handle_code(), false);
        };
        let wait_gen = self.advance_wake_gen(tid);

        let lock = shard.mutexes.get_or_insert_default(address);
        let deboost_old_owner = self.assign_mutex_pi_owner(address, lock, owner);
        self.slot(owner).add_held_waiter(address, tid);
        slot.waiting_owner.store(owner, Ordering::Release);
        lock.waiters.push(tid);
        slot.wait_has_timeout.store(false, Ordering::Release);
        slot.wait_addr.store(address, Ordering::Release);
        slot.wait_state.store(WAIT_STATE_MUTEX, Ordering::Release);

        let waiter_prio = slot.priority_acquire();
        let (owner_prio, owner_base) = self.slot(owner).load_priorities(Ordering::Acquire);
        let mirrored_need_pi = waiter_prio < owner_prio;

        if mirrored_need_pi || deboost_old_owner.is_some() {
            // Strict lock order: `SyncShard` -> `KernelContext`. Hold `shard`
            // across `block_sharded_waiter_for_gen` and PI updates when boost
            // or old-owner deboost is needed so `pop_mutex_handoff` observes
            // the boosted priority atomically.
            slot.block_state
                .store(pack_block_state(wait_gen, BS_IN_KERNEL), Ordering::Release);
            let mut blocked = false;
            hooks.with_kernel(|kernel| {
                blocked =
                    kernel.block_sharded_waiter_for_gen(tid, false, WaitKind::Plain, wait_gen);
                if let Some(old_owner) = deboost_old_owner {
                    kernel.update_priority_inheritance_pub(old_owner, None);
                }
                let need_pi = mirrored_need_pi
                    || kernel
                        .thread(tid)
                        .zip(kernel.thread(owner))
                        .is_some_and(|(w, o)| w.priority < o.priority);
                if need_pi {
                    kernel.update_priority_inheritance_pub(owner, None);
                }
            });
            drop(shard);
            return MutexWaitOutcome::new(0, blocked);
        }

        // Unboosted path: publish `BS_PRE_BLOCK` and drop `shard` BEFORE
        // spinning, direct shard-parking, or acquiring `KernelContext` so
        // concurrent `0x1B` unlocks never convoy behind `kernel.lock()` and
        // can hand off lock-free.
        let allow_shard_park = owner_base != u8::MAX;
        slot.block_state
            .store(pack_block_state(wait_gen, BS_PRE_BLOCK), Ordering::Release);
        drop(shard);

        let opts = WAIT_OPT_ALLOW_SPIN
            | if allow_shard_park {
                WAIT_OPT_SHARD_PARK
            } else {
                0
            };
        if slot
            .try_finish_pre_kernel_wait(self, hooks, tid, wait_gen, opts)
            .is_some()
        {
            return MutexWaitOutcome::new(0, false);
        }
        if self.current_wake_gen(tid) != wait_gen {
            return MutexWaitOutcome::new(0, false);
        }

        let mut blocked = false;
        hooks.with_kernel(|kernel| {
            blocked = kernel.block_sharded_waiter_for_gen(tid, false, WaitKind::Plain, wait_gen);
            if blocked {
                self.reconcile_unboosted_lock_pi(kernel, tid, wait_gen);
            }
        });
        MutexWaitOutcome::new(0, blocked)
    }

    /// Authoritative `KernelContext` PI check for unboosted `arbitrate_lock`
    /// closing stale mirrored priorities and concurrent `svcSetThreadPriority`
    /// races. Paired via Dekker `fence(SeqCst)` with `pop_mutex_handoff`'s
    /// `may_be_pi_boosted` so a concurrent `0x1B` unlock never leaves
    /// `live_owner` permanently boosted.
    fn reconcile_unboosted_lock_pi(
        &self,
        kernel: &mut KernelContext,
        tid: ThreadId,
        wait_gen: u64,
    ) {
        for _ in 0..4 {
            let Some(live_owner) = self.waiting_owner(tid) else {
                break;
            };
            let need_pi = kernel
                .thread(tid)
                .zip(kernel.thread(live_owner))
                .is_some_and(|(w, o)| w.priority < o.priority);
            if !need_pi {
                break;
            }
            kernel.update_priority_inheritance_pub(live_owner, None);
            std::sync::atomic::fence(Ordering::SeqCst);
            if self.current_wake_gen(tid) != wait_gen {
                kernel.update_priority_inheritance_pub(live_owner, None);
                break;
            }
            if self.waiting_owner(tid) != Some(live_owner) {
                kernel.update_priority_inheritance_pub(live_owner, None);
                continue;
            }
            break;
        }
    }

    /// Sharded `svcArbitrateUnlock` (`0x1B`): releases the address-keyed mutex
    /// under its shard lock, writes the guest lock word, attempts a lock-free
    /// `BS_PRE_BLOCK -> BS_WOKEN_PRE` handoff, drops the shard before invoking
    /// `KernelContext`, and bypasses `KernelContext` completely when zero
    /// waiters remain (or the popped waiter won `BS_WOKEN_PRE`) and no PI
    /// adjustment is needed.
    pub fn arbitrate_unlock<G: GuestContext, H: KernelSyncHooks>(
        &self,
        guest: &mut G,
        hooks: &mut H,
        current_tid: ThreadId,
        address: u64,
    ) {
        let shard_idx = sync_shard_index(address);
        let mut shard = self.shards[shard_idx].lock();
        let unlock_action = self.pop_mutex_handoff(guest, &mut shard, address);
        drop(shard);
        if let Some(wtid) = unlock_action.shard_unpark_tid() {
            hooks.unpark_shard_waiter(wtid);
        }
        if unlock_action.needs_kernel() {
            hooks.with_kernel(|kernel| {
                unlock_action.apply_in_kernel(kernel, Some(current_tid));
            });
        }
    }

    /// Sharded `svcWaitProcessWideKeyAtomic` (`0x1C`): locks both shards in
    /// ascending order, registers the condvar waiter, releases the mutex, and
    /// completes lock-free via `BS_PRE_BLOCK -> BS_WOKEN_PRE` when signaled
    /// before committing `BS_IN_KERNEL`.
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
            return CondVarWaitOutcome::unblocked(u64::from(invalid_address_code()));
        }
        let slot = self.slot(tid);
        slot.user_mutex_tag.store(tag, Ordering::Release);

        if timeout == 0 {
            // Zero timeout releases the mutex and immediately returns `TimedOut`
            // without registering on `cond_var` or blocking.
            self.arbitrate_unlock(guest, hooks, tid, mutex);
            return CondVarWaitOutcome::unblocked(u64::from(timed_out_code()));
        }

        let s_m = sync_shard_index(mutex);
        let s_c = sync_shard_index(cond_var);
        let mut two = self.lock_two(s_m, s_c);

        let wait_gen = self.advance_wake_gen(tid);
        let has_timeout = timeout > 0 && timeout < SENTINEL_INFINITE_TIMEOUT_NS;
        slot.block_state
            .store(pack_block_state(wait_gen, BS_PRE_BLOCK), Ordering::Release);

        // Announce waiter into shared bucket counter BEFORE storing `*cond_var = 1`
        // so `try_signal_idle_condvar` cannot clobber the published word.
        announce_condvar_waiter_in_buckets(&self.condvar_bucket_counts, cond_var);
        two.shard_b_mut()
            .condvars
            .get_or_insert_default(cond_var)
            .push(tid);
        slot.wait_mutex_addr.store(mutex, Ordering::Release);
        slot.wait_has_timeout.store(has_timeout, Ordering::Release);
        slot.wait_addr.store(cond_var, Ordering::Release);
        slot.wait_state.store(WAIT_STATE_CONDVAR, Ordering::Release);
        guest.atomic_store_u32(cond_var, 1);

        let unlock_action = self.pop_mutex_handoff(guest, two.shard_a_mut(), mutex);

        // Release BOTH `shard_a` (mutex) and `shard_b` (condvar) BEFORE
        // unparking any shard-parked mutex successor, pre-kernel spinning,
        // direct shard-parking, or acquiring `KernelContext` so concurrent
        // `0x1D` signals on `cond_var` never stall behind the global kernel lock.
        drop(two);
        if let Some(wtid) = unlock_action.shard_unpark_tid() {
            hooks.unpark_shard_waiter(wtid);
        }

        let allow_fast = !unlock_action.needs_kernel();
        let opts = WAIT_OPT_CONDVAR
            | if allow_fast {
                WAIT_OPT_ALLOW_SPIN | WAIT_OPT_SHARD_PARK
            } else {
                0
            }
            | if has_timeout { WAIT_OPT_HAS_TIMEOUT } else { 0 };
        if let Some(result) = slot.try_finish_pre_kernel_wait(self, hooks, tid, wait_gen, opts) {
            if unlock_action.needs_kernel() {
                hooks.with_kernel(|kernel| {
                    unlock_action.apply_in_kernel(kernel, Some(tid));
                });
            }
            return CondVarWaitOutcome::unblocked(u64::from(result));
        }

        if !unlock_action.needs_kernel() && self.current_wake_gen(tid) != wait_gen {
            let result = slot.pending_wake_result.load(Ordering::Acquire);
            return CondVarWaitOutcome::unblocked(u64::from(result));
        }

        let mut blocked = false;
        hooks.with_kernel(|kernel| {
            blocked =
                kernel.block_sharded_waiter_for_gen(tid, has_timeout, WaitKind::CondVar, wait_gen);
            unlock_action.apply_in_kernel(kernel, Some(tid));
            if blocked && self.waiting_owner(tid).is_some() {
                self.reconcile_unboosted_lock_pi(kernel, tid, wait_gen);
            }
        });

        if !blocked {
            let result = slot.pending_wake_result.load(Ordering::Acquire);
            return CondVarWaitOutcome::unblocked(u64::from(result));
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

        // Dekker `SeqCst` entry: announce this waiter (`fetch_add(1, SeqCst)`)
        // BEFORE reading/CASing guest memory via `atomic_load_u{32,64}_seqcst`
        // so a concurrent lock-free `svcSignalToAddress` (`store -> fence(SeqCst)
        // -> bucket.load(SeqCst)`) cannot observe `bucket == 0` after modifying
        // `*address` (C++20 31.11p6; avoids redundant `MFENCE`/`DMB ISH`).
        self.arbiter_bucket_counts[bucket].fetch_add(1, Ordering::SeqCst);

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
        slot.block_state
            .store(pack_block_state(wait_gen, BS_PRE_BLOCK), Ordering::Release);
        shard.arbiters.get_or_insert_default(address).push(tid);
        slot.wait_has_timeout.store(has_timeout, Ordering::Release);
        slot.wait_addr.store(address, Ordering::Release);
        slot.wait_state.store(WAIT_STATE_ARBITER, Ordering::Release);
        drop(shard);

        let opts = WAIT_OPT_ALLOW_SPIN
            | WAIT_OPT_SHARD_PARK
            | if has_timeout { WAIT_OPT_HAS_TIMEOUT } else { 0 };
        if let Some(result) = slot.try_finish_pre_kernel_wait(self, hooks, tid, wait_gen, opts) {
            return ArbiterWaitOutcome {
                result_x0: u64::from(result),
                blocked: false,
                wait_gen: 0,
            };
        }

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
    #[allow(clippy::too_many_lines)]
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

        if sig_type != 0 {
            let addend = if sig_type == 1 {
                1
            } else {
                let waiting_len = shard.arbiters.get(address).map_or(0, InlineWaiters::len);
                let waiting = i32::try_from(waiting_len).unwrap_or(i32::MAX);
                if waiting > 0 {
                    if count <= 0 {
                        -2
                    } else if waiting <= count {
                        -1
                    } else {
                        0
                    }
                } else {
                    1
                }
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

        let mut popped_stack = [0 as ThreadId; 8];
        let mut popped_len = 0usize;
        let mut popped_overflow: Vec<ThreadId> = Vec::new();
        let mut popped = 0u32;

        // Finalize each waiter's `pending_wake_result` and `wait_state = WAIT_STATE_NONE`
        // BEFORE decrementing `arbiter_bucket_counts` and BEFORE calling
        // `advance_wake_gen(wtid)` (which is the single atomic release point for
        // spinning pre-kernel waiters).
        self.pop_priority_waiters(&mut shard.arbiters, address, count, |wtid| {
            let wslot = self.slot(wtid);
            wslot.pending_wake_result.store(0, Ordering::Release);
            wslot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
            popped += 1;
            if popped_len < popped_stack.len() {
                popped_stack[popped_len] = wtid;
                popped_len += 1;
            } else {
                popped_overflow.push(wtid);
            }
        });
        let mut stack_buf = [(0 as ThreadId, 0u64); 8];
        let mut stack_len = 0usize;
        let mut overflow: Vec<(ThreadId, u64)> = Vec::new();
        let mut shard_unpark_stack = [0 as ThreadId; 8];
        let mut shard_unpark_len = 0usize;
        let mut shard_unpark_overflow: Vec<ThreadId> = Vec::new();
        if popped > 0 {
            self.arbiter_bucket_counts[arbiter_bucket_index(address)]
                .fetch_sub(popped, Ordering::Release);
            for &wtid in &popped_stack[..popped_len] {
                let wgen = self.advance_wake_gen(wtid);
                match self.slot(wtid).try_wake_fast(wgen - 1) {
                    FastWake::PreKernel => {}
                    FastWake::ShardParked => {
                        shard_unpark_stack[shard_unpark_len] = wtid;
                        shard_unpark_len += 1;
                    }
                    FastWake::NeedKernel => {
                        stack_buf[stack_len] = (wtid, wgen);
                        stack_len += 1;
                    }
                }
            }
            for wtid in popped_overflow {
                let wgen = self.advance_wake_gen(wtid);
                match self.slot(wtid).try_wake_fast(wgen - 1) {
                    FastWake::PreKernel => {}
                    FastWake::ShardParked => {
                        if shard_unpark_len < shard_unpark_stack.len() {
                            shard_unpark_stack[shard_unpark_len] = wtid;
                            shard_unpark_len += 1;
                        } else {
                            shard_unpark_overflow.push(wtid);
                        }
                    }
                    FastWake::NeedKernel => {
                        overflow.push((wtid, wgen));
                    }
                }
            }
        }
        drop(shard);

        for &wtid in &shard_unpark_stack[..shard_unpark_len] {
            hooks.unpark_shard_waiter(wtid);
        }
        for wtid in shard_unpark_overflow {
            hooks.unpark_shard_waiter(wtid);
        }
        if stack_len == 0 && overflow.is_empty() {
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
            // Read `wait_state` BEFORE `wake_gen`: wakers clear `wait_state`
            // to `WAIT_STATE_NONE` (`Release`) and then advance `wake_gen`
            // (`AcqRel`) before dropping the shard, so `advance_wake_gen` is
            // the single atomic release point for spinning pre-kernel waiters
            // (preventing trailing `wait_state = WAIT_STATE_NONE` stores from
            // clobbering a subsequent wait on another shard). After `drop(shard)`
            // any racing timeout sees `wake_gen != generation` and returns
            // `Some(false)` lock-free; in the ~2 ns window between the two
            // stores while the waker holds the shard, returning `None` falls
            // back harmlessly to the legacy kernel check (returning `false`).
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
        if let Some(queue) = shard.arbiters.get_mut(addr) {
            let before = queue.len();
            queue.retain(|&wtid| wtid != tid);
            removed = queue.len() != before;
            if queue.is_empty() {
                shard.arbiters.remove(addr);
            }
        }
        if !removed {
            drop(shard);
            return false;
        }
        self.arbiter_bucket_counts[arbiter_bucket_index(addr)].fetch_sub(1, Ordering::Release);
        slot.pending_wake_result
            .store(timed_out_code(), Ordering::Release);
        slot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
        let wake_gen = self.advance_wake_gen(tid);
        let fast = slot.try_wake_fast(wake_gen - 1);
        drop(shard);
        match fast {
            FastWake::PreKernel => return true,
            FastWake::ShardParked => {
                hooks.unpark_shard_waiter(tid);
                return true;
            }
            FastWake::NeedKernel => {}
        }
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
        if let Some(queue) = shard.condvars.get_mut(addr) {
            let before = queue.len();
            queue.retain(|&wtid| wtid != tid);
            removed = queue.len() != before;
            if queue.is_empty() {
                shard.condvars.remove(addr);
            }
        }
        if !removed {
            drop(shard);
            return false;
        }
        self.condvar_bucket_counts[arbiter_bucket_index(addr)].fetch_sub(1, Ordering::Release);
        slot.pending_wake_result
            .store(timed_out_code(), Ordering::Release);
        slot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
        let wake_gen = self.advance_wake_gen(tid);
        let fast = slot.try_wake_fast(wake_gen - 1);
        drop(shard);
        match fast {
            FastWake::PreKernel => return true,
            FastWake::ShardParked => {
                hooks.unpark_shard_waiter(tid);
                return true;
            }
            FastWake::NeedKernel => {}
        }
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
        if let Some(lock) = shard.mutexes.get_mut(addr) {
            let before = lock.waiters.len();
            lock.waiters.retain(|&wtid| wtid != tid);
            removed = lock.waiters.len() != before;
            if removed {
                old_owner = lock.pi_owner;
                if lock.waiters.is_empty() {
                    lock.pi_owner = None;
                    shard.mutexes.remove(addr);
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
        slot.waiting_owner.store(0, Ordering::Release);
        slot.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
        let wake_gen = self.advance_wake_gen(tid);
        let deboost_owner = old_owner.filter(|&o| {
            // PI Dekker fence paired with `KernelContext::update_priority_inheritance`
            // and `reconcile_unboosted_lock_pi` (only needed when an old PI owner exists).
            std::sync::atomic::fence(Ordering::SeqCst);
            self.may_be_pi_boosted(o)
        });
        let fast = slot.try_wake_fast(wake_gen - 1);
        drop(shard);
        match fast {
            FastWake::PreKernel => {
                if let Some(owner) = deboost_owner {
                    hooks.with_kernel(|kernel| {
                        kernel.update_priority_inheritance_pub(owner, None);
                    });
                }
                return true;
            }
            FastWake::ShardParked => {
                hooks.unpark_shard_waiter(tid);
                if let Some(owner) = deboost_owner {
                    hooks.with_kernel(|kernel| {
                        kernel.update_priority_inheritance_pub(owner, None);
                    });
                }
                return true;
            }
            FastWake::NeedKernel => {}
        }
        let mut woke = false;
        hooks.with_kernel(|kernel| {
            woke = kernel.complete_sharded_timeout_with_gen(tid, generation, wake_gen);
            if let Some(owner) = deboost_owner {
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
                    if let Some(queue) = shard.condvars.get_mut(addr) {
                        let before = queue.len();
                        queue.retain(|&wtid| wtid != tid);
                        removed = queue.len() != before;
                        if queue.is_empty() {
                            shard.condvars.remove(addr);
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
                    if let Some(queue) = shard.arbiters.get_mut(addr) {
                        let before = queue.len();
                        queue.retain(|&wtid| wtid != tid);
                        removed = queue.len() != before;
                        if queue.is_empty() {
                            shard.arbiters.remove(addr);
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
                    if let Some(lock) = shard.mutexes.get_mut(addr) {
                        let before = lock.waiters.len();
                        lock.waiters.retain(|&wtid| wtid != tid);
                        if lock.waiters.len() != before {
                            old_owner = lock.pi_owner;
                            if lock.waiters.is_empty() {
                                lock.pi_owner = None;
                                shard.mutexes.remove(addr);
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
                        let lock = shard.mutexes.get_or_insert_default(mutex_addr);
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
                        let waiter_prio = slot_w.priority_acquire();
                        let owner_prio = self.slot(owner).priority_acquire();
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
            // Publish `pending_wake_result` and clear `wait_state` strictly
            // BEFORE `advance_wake_gen` releases the spinning pre-kernel waiter
            // (note: `*mutex_addr` already holds `tag`).
            slot_w.pending_wake_result.store(result, Ordering::Release);
            slot_w.wait_state.store(WAIT_STATE_NONE, Ordering::Release);
            let wake_gen = self.advance_wake_gen(waiter_tid);
            let fast = slot_w.try_wake_fast(wake_gen - 1);
            drop(shard);
            match fast {
                FastWake::PreKernel => {}
                FastWake::ShardParked => hooks.unpark_shard_waiter(waiter_tid),
                FastWake::NeedKernel => {
                    hooks.with_kernel(|kernel| {
                        kernel.wake_sharded_waiter_with_gen(waiter_tid, result, wake_gen);
                    });
                }
            }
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
        queues: &mut SmallAddrMap<InlineWaiters<ThreadId>>,
        address: u64,
        count: i32,
        mut on_pop: impl FnMut(ThreadId),
    ) {
        let Some(queue) = queues.get_mut(address) else {
            return;
        };
        if queue.is_empty() {
            queues.remove(address);
            return;
        }
        // Use live dynamic priority for each queued waiter in case PI changed it.
        if count == 1 {
            let mut best_idx = 0usize;
            let mut best_prio = self.slot(queue.get(0)).priority_acquire();
            for (i, &wtid) in queue.iter().enumerate().skip(1) {
                let p = self.slot(wtid).priority_acquire();
                if p < best_prio {
                    best_prio = p;
                    best_idx = i;
                }
            }
            let woken = queue.remove(best_idx);
            if queue.is_empty() {
                queues.remove(address);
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
            let mut drained = queues.remove(address).unwrap_or_default();
            drained.drain_sorted_by_key(
                |&wtid| usize::from(self.slot(wtid).priority_acquire()),
                on_pop,
            );
            return;
        }
        for _ in 0..take {
            let mut best_idx = 0usize;
            let mut best_prio = self.slot(queue.get(0)).priority_acquire();
            for (i, &wtid) in queue.iter().enumerate().skip(1) {
                let p = self.slot(wtid).priority_acquire();
                if p < best_prio {
                    best_prio = p;
                    best_idx = i;
                }
            }
            on_pop(queue.remove(best_idx));
        }
        if queue.is_empty() {
            queues.remove(address);
        }
    }

    fn pop_mutex_handoff<G: GuestContext>(
        &self,
        guest: &mut G,
        shard: &mut SyncShardState,
        address: u64,
    ) -> MutexUnlockAction {
        let Some(lock) = shard.mutexes.get_mut(address) else {
            guest.atomic_store_u32(address, 0);
            return MutexUnlockAction::EMPTY;
        };
        let old_pi_owner = lock.pi_owner;
        if lock.waiters.is_empty() {
            lock.pi_owner = None;
            shard.mutexes.remove(address);
            if let Some(old) = old_pi_owner {
                self.slot(old).remove_all_for_mutex(address);
            }
            guest.atomic_store_u32(address, 0);
            let deboost_old_owner = old_pi_owner.filter(|&old| {
                // PI Dekker fence paired with `KernelContext::update_priority_inheritance`
                // and `reconcile_unboosted_lock_pi` (skipped when `old_pi_owner` is `None`).
                std::sync::atomic::fence(Ordering::SeqCst);
                self.may_be_pi_boosted(old)
            });
            return MutexUnlockAction {
                deboost_old_owner,
                ..MutexUnlockAction::EMPTY
            };
        }

        let (best, best_prio) = if lock.waiters.len() == 1 {
            (lock.waiters.pop_front().expect("len == 1"), u8::MAX)
        } else {
            let mut best_idx = 0usize;
            let mut best_prio = self.slot(lock.waiters.get(0)).priority_acquire();
            for (i, &wtid) in lock.waiters.iter().enumerate().skip(1) {
                let p = self.slot(wtid).priority_acquire();
                if p < best_prio {
                    best_prio = p;
                    best_idx = i;
                }
            }
            (lock.waiters.remove(best_idx), best_prio)
        };

        if let Some(old) = old_pi_owner {
            self.slot(old).remove_all_for_mutex(address);
        }
        // Complete ALL slot cleanup (`user_mutex_tag.load`, `pending_wake_result`,
        // `waiting_owner = 0`, `wait_state = WAIT_STATE_NONE`, `add_held_waiters_batch`)
        // AND the guest mutex lock-word store strictly BEFORE `advance_wake_gen(best)`:
        // `advance_wake_gen(best)` is the single atomic release point for a spinning
        // pre-kernel waiter (`current_wake_gen != wait_gen`), so `best` must NEVER
        // resume guest userspace while `*address` or `best_slot.wait_state` is still
        // pending writes from this waker.
        let best_slot = self.slot(best);
        let tag = best_slot.user_mutex_tag.load(Ordering::Acquire);
        best_slot.pending_wake_result.store(0, Ordering::Release);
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
                min_p = min_p.min(wslot.priority_acquire());
            }
            min_p
        } else {
            lock.pi_owner = None;
            shard.mutexes.remove(address);
            u8::MAX
        };

        let word = if more_waiters {
            tag | MUTEX_HAS_LISTENERS_MASK
        } else {
            tag
        };
        guest.atomic_store_u32(address, word);

        // Single atomic release point for `best`, followed by the PI Dekker
        // fence (only needed when `old_pi_owner` is `Some`, pairing
        // `remove_all_for_mutex` + `waiting_owner = 0` + `advance_wake_gen`
        // with `KernelContext::update_priority_inheritance` and unboosted
        // `arbitrate_lock`'s `reconcile_unboosted_lock_pi`) and the
        // generation-tagged `try_wake_fast` handoff (`BS_PRE_BLOCK -> BS_WOKEN_PRE`
        // or `BS_PARKED_SHARD -> BS_WOKEN_SHARD`).
        let wake_gen = self.advance_wake_gen(best);
        let deboost_old_owner = old_pi_owner.filter(|&old| {
            std::sync::atomic::fence(Ordering::SeqCst);
            self.may_be_pi_boosted(old)
        });
        let woken_wake = best_slot.try_wake_fast(wake_gen - 1);

        MutexUnlockAction {
            deboost_old_owner,
            woken: Some(best),
            woken_wake,
            woken_prio: best_prio,
            wake_gen,
            more_waiters,
            min_remaining_prio,
        }
    }
}

#[derive(Clone, Copy)]
struct MutexUnlockAction {
    deboost_old_owner: Option<ThreadId>,
    woken: Option<ThreadId>,
    woken_wake: FastWake,
    woken_prio: u8,
    wake_gen: u64,
    more_waiters: bool,
    min_remaining_prio: u8,
}

impl MutexUnlockAction {
    const EMPTY: Self = Self {
        deboost_old_owner: None,
        woken: None,
        woken_wake: FastWake::PreKernel,
        woken_prio: u8::MAX,
        wake_gen: 0,
        more_waiters: false,
        min_remaining_prio: u8::MAX,
    };

    const fn shard_unpark_tid(&self) -> Option<ThreadId> {
        if matches!(self.woken_wake, FastWake::ShardParked) {
            self.woken
        } else {
            None
        }
    }

    const fn needs_kernel(&self) -> bool {
        (self.woken.is_some() && matches!(self.woken_wake, FastWake::NeedKernel))
            || self.deboost_old_owner.is_some()
            || (self.woken.is_some()
                && self.more_waiters
                && self.min_remaining_prio < self.woken_prio)
    }

    fn apply_in_kernel(self, kernel: &mut KernelContext, current_tid: Option<ThreadId>) {
        if matches!(self.woken_wake, FastWake::NeedKernel) {
            if let Some(next) = self.woken {
                kernel.wake_sharded_waiter_with_gen(next, 0, self.wake_gen);
            }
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
        KernelSyncHooks, MutexWaitOutcome, SENTINEL_INFINITE_TIMEOUT_NS, SLOT_CHUNK_SIZE,
        SLOT_CHUNKS, SyncTable, arbiter_bucket_index, boxed_array, invalid_address_code,
        invalid_enum_value_code, invalid_handle_code, invalid_mem_state_code, invalid_state_code,
        sync_shard_index, timed_out_code,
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
    fn mutex_wait_rejects_dead_owners_and_invalid_addresses() {
        struct SimpleHooks<'a>(&'a mut KernelContext, u32);
        impl KernelSyncHooks for SimpleHooks<'_> {
            fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
                self.1 += 1;
                f(self.0);
            }
        }
        struct UnmappedGuest;
        impl GuestContext for UnmappedGuest {
            fn read_register(&self, _index: usize) -> u64 {
                0
            }
            fn write_register(&mut self, _index: usize, _value: u64) {}
            fn read_memory(&self, _address: u64, _len: usize) -> Vec<u8> {
                Vec::new()
            }
            fn write_memory(&mut self, _address: u64, _data: &[u8]) {}
        }

        let mut kernel = KernelContext::new(4);
        let pid = kernel
            .create_process(1, "dead_owner", KProcessCapabilities::default())
            .unwrap();
        let owner = kernel.create_thread(pid, "owner", 0, 0, 0, 40, 0);
        let waiter = kernel.create_thread(pid, "waiter", 0, 0, 0, 44, 1);
        kernel.start_thread(owner);
        kernel.start_thread(waiter);
        let [closed, open] = [(); 2].map(|()| kernel.generate_thread_handle(pid, owner).unwrap());
        assert!(kernel.close_handle(pid, closed));
        let tag = |handle: i32| u32::from_ne_bytes(handle.to_ne_bytes());
        let table = kernel.sync_table();
        let addr = 0x1000u64;
        let guest_with_owner = |tag: u32, base: u64| WordGuest {
            word: u64::from(tag | MUTEX_HAS_LISTENERS_MASK),
            base,
        };
        let mut hooks = SimpleHooks(&mut kernel, 0);

        let guest = guest_with_owner(tag(open), addr + 2);
        assert_eq!(
            table.mutex_wait(&guest, &mut hooks, waiter, tag(open), addr + 2, 1),
            MutexWaitOutcome::new(invalid_address_code(), false)
        );
        assert_eq!(
            table.mutex_wait(&UnmappedGuest, &mut hooks, waiter, tag(open), addr, 1),
            MutexWaitOutcome::new(invalid_mem_state_code(), false)
        );
        // A closed handle, none at all, and one that was never given out.
        for dead in [tag(closed), 0, 0x1234_8000] {
            let guest = guest_with_owner(dead, addr);
            assert_eq!(
                table.mutex_wait(&guest, &mut hooks, waiter, dead, addr, 1),
                MutexWaitOutcome::new(invalid_handle_code(), false),
                "{dead:#x}"
            );
            assert!(!table.arbitrate_lock(&guest, &mut hooks, waiter, dead, addr, 1));
        }
        assert_eq!(hooks.1, 0);
        assert!(hooks.0.thread(waiter).unwrap().is_runnable());
        assert!(table.describe_wait(waiter).is_none());

        // Not an error: the owner changed before the lock was taken.
        let mut guest = guest_with_owner(tag(open), addr);
        assert_eq!(
            table.mutex_wait(&guest, &mut hooks, waiter, tag(closed), addr, 1),
            MutexWaitOutcome::new(0, false)
        );
        // None of the rejected waits is left in the queue.
        assert_eq!(
            table.mutex_wait(&guest, &mut hooks, waiter, tag(open), addr, 1),
            MutexWaitOutcome::new(0, true)
        );
        assert!(!hooks.0.thread(waiter).unwrap().is_runnable());
        table.arbitrate_unlock(&mut guest, &mut hooks, owner, addr);
        assert!(hooks.0.thread(waiter).unwrap().is_runnable());
        assert_eq!(guest.atomic_load_u32(addr), Some(1));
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
        let mutex_addr = 0x1000u64;
        let shard_idx = sync_shard_index(mutex_addr);

        // 1. Stale mirrored waiter priority (`44 >= 40`) racing with a higher
        //    authoritative priority (`20 < 40`) in `KernelContext`: unboosted
        //    `arbitrate_lock` drops `SyncShard` BEFORE `with_kernel`, yet STILL
        //    boosts `owner` to `20`, and `0x1B` cleanly restores `owner` to `40`.
        sync_table.sync_thread_priority(waiter, 44, 44, false);
        let mut guest = WordGuest {
            word: u64::from(owner_tag | MUTEX_HAS_LISTENERS_MASK),
            base: mutex_addr,
        };
        let mut hooks = ShardCheckHooks {
            kernel: &mut kernel,
            table: &sync_table,
            shard_idx,
            saw_shard_locked: true,
        };
        let blocked = sync_table.arbitrate_lock(
            &guest, &mut hooks, waiter, owner_tag, mutex_addr, waiter_tag,
        );
        assert!(blocked);
        assert!(
            !hooks.saw_shard_locked,
            "unboosted arbitrate_lock must drop SyncShard before KernelContext"
        );
        assert!(sync_table.shards[shard_idx].inner.try_lock().is_some());
        assert!(!kernel.thread(waiter).unwrap().is_runnable());
        assert_eq!(kernel.thread(owner).unwrap().priority, 20);
        assert_eq!(sync_table.slot(owner).priority_acquire(), 20);

        let mut unlock_hooks = ShardCheckHooks {
            kernel: &mut kernel,
            table: &sync_table,
            shard_idx,
            saw_shard_locked: true,
        };
        sync_table.arbitrate_unlock(&mut guest, &mut unlock_hooks, owner, mutex_addr);
        assert_eq!(kernel.thread(owner).unwrap().priority, 40);
        assert_eq!(sync_table.slot(owner).priority_acquire(), 40);
        assert!(kernel.thread(waiter).unwrap().is_runnable());

        // 2. When mirrored priority DOES require PI (`20 < 40`), `arbitrate_lock`
        //    holds `SyncShard` across `with_kernel` and boosts `owner` atomically.
        sync_table.sync_thread_priority(waiter, 20, 20, false);
        guest.word = u64::from(owner_tag | MUTEX_HAS_LISTENERS_MASK);
        let mut pi_hooks = ShardCheckHooks {
            kernel: &mut kernel,
            table: &sync_table,
            shard_idx,
            saw_shard_locked: false,
        };
        let blocked_pi = sync_table.arbitrate_lock(
            &guest,
            &mut pi_hooks,
            waiter,
            owner_tag,
            mutex_addr,
            waiter_tag,
        );
        assert!(blocked_pi);
        assert!(
            pi_hooks.saw_shard_locked,
            "PI-boosted arbitrate_lock must hold SyncShard across KernelContext"
        );
        assert_eq!(kernel.thread(owner).unwrap().priority, 20);
        let mut unlock_hooks2 = ShardCheckHooks {
            kernel: &mut kernel,
            table: &sync_table,
            shard_idx,
            saw_shard_locked: true,
        };
        sync_table.arbitrate_unlock(&mut guest, &mut unlock_hooks2, owner, mutex_addr);
        assert_eq!(kernel.thread(owner).unwrap().priority, 40);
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

    #[test]
    fn small_addr_map_inline_overflow_and_disjointness() {
        use super::SmallAddrMap;

        let mut map: SmallAddrMap<u32> = SmallAddrMap::default();
        // Fill all 4 inline slots without allocating `overflow`.
        for i in 1u64..=4 {
            *map.get_or_insert_default(i * 4) = u32::try_from(i * 10).unwrap();
        }
        assert!(map.overflow.is_none());
        assert_eq!(map.get(4), Some(&10));
        assert_eq!(map.get(16), Some(&40));

        // 5th and 6th entries spill cleanly to `overflow`.
        *map.get_or_insert_default(20) = 50;
        *map.get_or_insert_default(24) = 60;
        assert!(map.overflow.is_some());
        assert_eq!(map.get(20), Some(&50));
        assert_eq!(map.get(24), Some(&60));

        // Removing an inline key frees a slot, yet `get_or_insert_default` for
        // a key already in `overflow` MUST update the overflow entry rather than
        // creating a duplicate in `inline`.
        assert_eq!(map.remove(8), Some(20));
        assert_eq!(map.get(8), None);
        *map.get_or_insert_default(20) = 55;
        assert_eq!(map.get(20), Some(&55));
        assert_eq!(map.remove(20), Some(55));
        assert_eq!(map.get(20), None);
        assert_eq!(map.remove(4), Some(10));
        assert_eq!(map.remove(16), Some(40));
        assert_eq!(map.remove(12), Some(30));
        assert_eq!(map.remove(24), Some(60));
        assert_eq!(map.len, 0);
    }

    #[derive(Clone)]
    struct AtomicPairGuest {
        base: u64,
        words: Arc<[AtomicU32; 2]>,
    }

    impl AtomicPairGuest {
        fn new(base: u64, w0: u32, w1: u32) -> Self {
            Self {
                base,
                words: Arc::new([AtomicU32::new(w0), AtomicU32::new(w1)]),
            }
        }

        fn word(&self, address: u64) -> Option<&AtomicU32> {
            match address.checked_sub(self.base)? {
                0 => Some(&self.words[0]),
                4 => Some(&self.words[1]),
                _ => None,
            }
        }
    }

    impl GuestContext for AtomicPairGuest {
        fn read_register(&self, _index: usize) -> u64 {
            0
        }
        fn write_register(&mut self, _index: usize, _value: u64) {}
        fn read_memory(&self, address: u64, len: usize) -> Vec<u8> {
            let mut out = vec![0u8; len];
            if len == 4 {
                if let Some(w) = self.word(address) {
                    out.copy_from_slice(&w.load(Ordering::Acquire).to_le_bytes());
                }
            }
            out
        }
        fn write_memory(&mut self, address: u64, data: &[u8]) {
            if data.len() == 4 {
                if let Some(w) = self.word(address) {
                    w.store(
                        u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
                        Ordering::Release,
                    );
                }
            }
        }
        fn atomic_load_u32(&self, address: u64) -> Option<u32> {
            self.word(address).map(|w| w.load(Ordering::Acquire))
        }
        fn atomic_load_u32_seqcst(&self, address: u64) -> Option<u32> {
            self.word(address).map(|w| w.load(Ordering::SeqCst))
        }
        fn atomic_store_u32(&mut self, address: u64, value: u32) -> bool {
            self.word(address).is_some_and(|w| {
                w.store(value, Ordering::Release);
                true
            })
        }
        fn atomic_compare_exchange_u32(
            &mut self,
            address: u64,
            current: u32,
            new: u32,
        ) -> Option<Result<u32, u32>> {
            self.word(address)
                .map(|w| w.compare_exchange(current, new, Ordering::AcqRel, Ordering::Acquire))
        }
    }

    struct RegsGuest([u64; 8]);

    impl GuestContext for RegsGuest {
        fn read_register(&self, index: usize) -> u64 {
            self.0.get(index).copied().unwrap_or(0)
        }
        fn write_register(&mut self, index: usize, value: u64) {
            if let Some(slot) = self.0.get_mut(index) {
                *slot = value;
            }
        }
        fn read_memory(&self, _address: u64, len: usize) -> Vec<u8> {
            vec![0; len]
        }
        fn write_memory(&mut self, _address: u64, _data: &[u8]) {}
    }

    struct LockedKernelHooks<'a> {
        kernel: &'a Arc<parking_lot::Mutex<KernelContext>>,
        wake_cv: &'a Arc<parking_lot::Condvar>,
        spin_iters: u32,
        kernel_calls: usize,
    }

    impl KernelSyncHooks for LockedKernelHooks<'_> {
        fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
            self.kernel_calls += 1;
            let mut k = self.kernel.lock();
            f(&mut k);
            self.wake_cv.notify_all();
        }

        fn pre_kernel_spin_iters(&self) -> u32 {
            self.spin_iters
        }
    }

    struct DeterministicPreKernelHooks<'a> {
        kernel: &'a Arc<parking_lot::Mutex<KernelContext>>,
        wake_cv: &'a Arc<parking_lot::Condvar>,
        in_pre_block: &'a Arc<std::sync::atomic::AtomicBool>,
        waker_done: &'a Arc<std::sync::atomic::AtomicBool>,
        kernel_calls: usize,
        pre_kernel_wakes: usize,
    }

    impl KernelSyncHooks for DeterministicPreKernelHooks<'_> {
        fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
            self.kernel_calls += 1;
            let mut k = self.kernel.lock();
            f(&mut k);
            self.wake_cv.notify_all();
        }

        fn pre_kernel_spin_iters(&self) -> u32 {
            self.in_pre_block.store(true, Ordering::Release);
            while !self.waker_done.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            1
        }

        fn on_pre_kernel_wake(&mut self) {
            self.pre_kernel_wakes += 1;
        }
    }

    fn wait_until_runnable(
        kernel: &parking_lot::Mutex<KernelContext>,
        wake_cv: &parking_lot::Condvar,
        tid: super::ThreadId,
    ) {
        let mut k = kernel.lock();
        while !k
            .thread(tid)
            .is_some_and(crate::threading::KThread::is_runnable)
        {
            wake_cv.wait(&mut k);
        }
    }

    /// Concurrent `0x34 <-> 0x35` Dekker + `BS_PRE_BLOCK -> BS_WOKEN_PRE /
    /// BS_IN_KERNEL` stress test: verifies zero lost wakeups across both fast
    /// lock-free pre-kernel handoffs (zero `KernelContext` calls) and in-kernel
    /// waits.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn arbiter_wait_signal_dekker_pre_kernel_handoff_stress() {
        const ROUNDS: u32 = 300;
        const ADDR: u64 = 0x5000;

        let mut k = KernelContext::new(4);
        let pid = k
            .create_process(1, "arb_stress", KProcessCapabilities::default())
            .unwrap();
        let waiter = k.create_thread(pid, "waiter", 0, 0, 0, 44, 0);
        k.start_thread(waiter);
        let sync_table = k.sync_table();
        let arbiter_buckets = k.arbiter_bucket_counts();
        let bucket = arbiter_bucket_index(ADDR);
        let kernel = Arc::new(parking_lot::Mutex::new(k));
        let wake_cv = Arc::new(parking_lot::Condvar::new());
        let guest = AtomicPairGuest::new(ADDR, 0, 0);

        // 1. Deterministic pre-kernel `BS_PRE_BLOCK -> BS_WOKEN_PRE` handoff:
        //    ZERO `KernelContext` locks on BOTH `0x34` waiter and `0x35` waker.
        let in_pre_block = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let waker_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let det_table = Arc::clone(&sync_table);
        let det_kernel = Arc::clone(&kernel);
        let det_cv = Arc::clone(&wake_cv);
        let det_in = Arc::clone(&in_pre_block);
        let det_done = Arc::clone(&waker_done);
        let mut det_guest = guest.clone();
        let det_waiter = std::thread::spawn(move || {
            let mut hooks = DeterministicPreKernelHooks {
                kernel: &det_kernel,
                wake_cv: &det_cv,
                in_pre_block: &det_in,
                waker_done: &det_done,
                kernel_calls: 0,
                pre_kernel_wakes: 0,
            };
            let out = det_table.arbiter_wait(
                &mut det_guest,
                &mut hooks,
                waiter,
                ArbiterWaitRequest {
                    address: ADDR,
                    arb_type: 2,
                    raw_value: 0,
                    timeout: -1,
                },
            );
            (out, hooks.kernel_calls, hooks.pre_kernel_wakes)
        });
        while !in_pre_block.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let mut s_guest = guest.clone();
        assert!(s_guest.atomic_store_u32(ADDR, 1));
        let mut s_hooks = LockedKernelHooks {
            kernel: &kernel,
            wake_cv: &wake_cv,
            spin_iters: 0,
            kernel_calls: 0,
        };
        assert_eq!(
            sync_table.arbiter_signal(&mut s_guest, &mut s_hooks, ADDR, 0, 0, 1),
            0
        );
        waker_done.store(true, Ordering::Release);
        let (det_out, w_kcalls, w_pre) = det_waiter.join().expect("det waiter");
        assert_eq!(
            det_out,
            ArbiterWaitOutcome {
                result_x0: 0,
                blocked: false,
                wait_gen: 0,
            }
        );
        assert_eq!(
            w_kcalls, 0,
            "pre-kernel 0x34 waiter must skip KernelContext"
        );
        assert_eq!(
            s_hooks.kernel_calls, 0,
            "pre-kernel 0x35 waker must skip KernelContext"
        );
        assert_eq!(w_pre, 1);
        assert_eq!(arbiter_buckets[bucket].load(Ordering::SeqCst), 0);

        // 2. Concurrent Dekker stress mixing pre-kernel spin (`spin_iters = 32`)
        //    and immediate `BS_IN_KERNEL` (`spin_iters = 0`) across 300 rounds.
        let round_ready = Arc::new(AtomicU32::new(0));
        let round_done = Arc::new(AtomicU32::new(0));

        let w_table = Arc::clone(&sync_table);
        let w_kernel = Arc::clone(&kernel);
        let w_cv = Arc::clone(&wake_cv);
        let mut w_guest = guest;
        let w_ready = Arc::clone(&round_ready);
        let w_done = Arc::clone(&round_done);
        let w_thread = std::thread::spawn(move || {
            for r in 1..=ROUNDS {
                while w_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                let mut hooks = LockedKernelHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    spin_iters: if r % 2 == 0 { 32 } else { 0 },
                    kernel_calls: 0,
                };
                let out = w_table.arbiter_wait(
                    &mut w_guest,
                    &mut hooks,
                    waiter,
                    ArbiterWaitRequest {
                        address: ADDR,
                        arb_type: 2,
                        raw_value: 0,
                        timeout: -1,
                    },
                );
                if out.blocked {
                    wait_until_runnable(&w_kernel, &w_cv, waiter);
                } else {
                    assert!(
                        out.result_x0 == 0 || out.result_x0 == u64::from(invalid_state_code()),
                        "unexpected arbiter_wait result: {:#x}",
                        out.result_x0
                    );
                }
                w_done.store(r, Ordering::Release);
            }
        });

        for r in 1..=ROUNDS {
            assert!(s_guest.atomic_store_u32(ADDR, 0));
            round_ready.store(r, Ordering::Release);
            if r % 3 == 0 {
                std::thread::yield_now();
            } else if r % 5 == 0 {
                for _ in 0..8 {
                    std::hint::spin_loop();
                }
            }
            assert!(s_guest.atomic_store_u32(ADDR, 1));
            // Exact Opt #5.1 Dekker check: Relaxed pre-check, full SeqCst
            // fence + SeqCst load before skipping `arbiter_signal`.
            let needs_signal = if arbiter_buckets[bucket].load(Ordering::Relaxed) == 0 {
                std::sync::atomic::fence(Ordering::SeqCst);
                arbiter_buckets[bucket].load(Ordering::SeqCst) != 0
            } else {
                true
            };
            if needs_signal {
                assert_eq!(
                    sync_table.arbiter_signal(&mut s_guest, &mut s_hooks, ADDR, 0, 0, 1),
                    0
                );
            }
            while round_done.load(Ordering::Acquire) < r {
                std::hint::spin_loop();
            }
        }
        w_thread.join().expect("stress waiter finished");
        assert_eq!(arbiter_buckets[bucket].load(Ordering::SeqCst), 0);
    }

    /// `0x1C -> 0x1D (held mutex transfer) -> 0x1B` pre-kernel `BS_PRE_BLOCK ->
    /// BS_WOKEN_PRE` handoff (zero `KernelContext` locks) plus 3-thread
    /// concurrent `0x1C` / `0x1D -> 0x1B` / `try_timeout_for_generation` race.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn condvar_transfer_unlock_pre_kernel_handoff_vs_timeout_race() {
        use super::CondVarWaitOutcome;
        use crate::threading::WaitResultSlot;

        const MUTEX_ADDR: u64 = 0x6000;
        const CV_ADDR: u64 = 0x6004;
        const ROUNDS: u32 = 200;

        let mut k = KernelContext::new(4);
        let pid = k
            .create_process(1, "cv_handoff", KProcessCapabilities::default())
            .unwrap();
        let waiter = k.create_thread(pid, "waiter", 0, 0, 0, 44, 0);
        let signaler = k.create_thread(pid, "signaler", 0, 0, 0, 44, 1);
        k.start_thread(waiter);
        k.start_thread(signaler);
        let waiter_slot = Arc::new(WaitResultSlot::new());
        k.attach_wait_result_slot(waiter, Arc::clone(&waiter_slot));
        let waiter_tag =
            u32::from_ne_bytes(k.generate_thread_handle(pid, waiter).unwrap().to_ne_bytes());
        let signaler_tag = u32::from_ne_bytes(
            k.generate_thread_handle(pid, signaler)
                .unwrap()
                .to_ne_bytes(),
        );
        let sync_table = k.sync_table();
        let cv_buckets = k.condvar_bucket_counts();
        let cv_bucket = arbiter_bucket_index(CV_ADDR);
        let kernel = Arc::new(parking_lot::Mutex::new(k));
        let wake_cv = Arc::new(parking_lot::Condvar::new());
        let guest = AtomicPairGuest::new(MUTEX_ADDR, waiter_tag, 0);

        // 1. Deterministic `0x1C -> 0x1D (held mutex transfer) -> 0x1B`:
        //    `0x1D` transfers `waiter` without touching `block_state`, and
        //    `0x1B` claims `BS_PRE_BLOCK -> BS_WOKEN_PRE` with ZERO kernel locks!
        let in_pre_block = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let waker_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let det_table = Arc::clone(&sync_table);
        let det_kernel = Arc::clone(&kernel);
        let det_cv = Arc::clone(&wake_cv);
        let det_in = Arc::clone(&in_pre_block);
        let det_done = Arc::clone(&waker_done);
        let mut det_guest = guest.clone();
        let det_waiter = std::thread::spawn(move || {
            let mut hooks = DeterministicPreKernelHooks {
                kernel: &det_kernel,
                wake_cv: &det_cv,
                in_pre_block: &det_in,
                waker_done: &det_done,
                kernel_calls: 0,
                pre_kernel_wakes: 0,
            };
            let out = det_table.condvar_wait(
                &mut det_guest,
                &mut hooks,
                waiter,
                CondVarWaitRequest {
                    mutex: MUTEX_ADDR,
                    cond_var: CV_ADDR,
                    tag: waiter_tag,
                    timeout: -1,
                },
            );
            (out, hooks.kernel_calls, hooks.pre_kernel_wakes)
        });
        while !in_pre_block.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        assert_eq!(guest.atomic_load_u32(MUTEX_ADDR), Some(0));
        assert_eq!(
            sync_table.slot(waiter).wait_state.load(Ordering::Acquire),
            super::WAIT_STATE_CONDVAR
        );
        let mut s_guest = guest.clone();
        assert!(s_guest.atomic_store_u32(MUTEX_ADDR, signaler_tag));
        let mut s_hooks = LockedKernelHooks {
            kernel: &kernel,
            wake_cv: &wake_cv,
            spin_iters: 0,
            kernel_calls: 0,
        };
        sync_table.condvar_signal(&mut s_guest, &mut s_hooks, signaler, CV_ADDR, 1);
        assert_eq!(
            sync_table.slot(waiter).wait_state.load(Ordering::Acquire),
            super::WAIT_STATE_CONDVAR_MUTEX
        );
        assert_eq!(s_hooks.kernel_calls, 0);
        sync_table.arbitrate_unlock(&mut s_guest, &mut s_hooks, signaler, MUTEX_ADDR);
        waker_done.store(true, Ordering::Release);
        let (det_out, w_kcalls, w_pre) = det_waiter.join().expect("det cv waiter");
        assert_eq!(
            det_out,
            CondVarWaitOutcome {
                result_x0: 0,
                blocked: false,
                wait_gen: 0,
            }
        );
        assert_eq!(
            w_kcalls, 0,
            "0x1C waiter must skip KernelContext on pre-kernel handoff"
        );
        assert_eq!(
            s_hooks.kernel_calls, 0,
            "0x1D+0x1B must skip KernelContext on pre-kernel handoff"
        );
        assert_eq!(w_pre, 1);
        assert_eq!(guest.atomic_load_u32(MUTEX_ADDR), Some(waiter_tag));
        assert_eq!(cv_buckets[cv_bucket].load(Ordering::SeqCst), 0);

        // 2. Concurrent 3-thread race: `0x1C` (finite timeout) vs `0x1D -> 0x1B`
        //    vs `try_timeout_for_generation` across 200 rounds.
        let round_ready = Arc::new(AtomicU32::new(0));
        let waiter_done = Arc::new(AtomicU32::new(0));
        let signaler_done = Arc::new(AtomicU32::new(0));
        let timeout_done = Arc::new(AtomicU32::new(0));
        let waiter_outcome = Arc::new(AtomicU32::new(0));
        let expected_gen = Arc::new(std::sync::atomic::AtomicU64::new(0));

        let w_table = Arc::clone(&sync_table);
        let w_kernel = Arc::clone(&kernel);
        let w_cv = Arc::clone(&wake_cv);
        let mut w_guest = guest.clone();
        let w_slot = Arc::clone(&waiter_slot);
        let w_ready = Arc::clone(&round_ready);
        let w_done = Arc::clone(&waiter_done);
        let w_res = Arc::clone(&waiter_outcome);
        let w_thread = std::thread::spawn(move || {
            for r in 1..=ROUNDS {
                while w_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                let mut hooks = LockedKernelHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    spin_iters: if r % 2 == 0 { 32 } else { 0 },
                    kernel_calls: 0,
                };
                let out = w_table.condvar_wait(
                    &mut w_guest,
                    &mut hooks,
                    waiter,
                    CondVarWaitRequest {
                        mutex: MUTEX_ADDR,
                        cond_var: CV_ADDR,
                        tag: waiter_tag,
                        timeout: 1_000_000,
                    },
                );
                let result_code = if out.blocked {
                    wait_until_runnable(&w_kernel, &w_cv, waiter);
                    w_slot.take().map_or(0, |(code, _)| code)
                } else {
                    u32::try_from(out.result_x0).unwrap_or(u32::MAX)
                };
                w_res.store(result_code, Ordering::Release);
                w_done.store(r, Ordering::Release);
            }
        });

        let sig_table = Arc::clone(&sync_table);
        let sig_kernel = Arc::clone(&kernel);
        let sig_cv = Arc::clone(&wake_cv);
        let mut sig_guest = guest.clone();
        let sig_ready = Arc::clone(&round_ready);
        let sig_done = Arc::clone(&signaler_done);
        let sig_thread = std::thread::spawn(move || {
            let mut hooks = LockedKernelHooks {
                kernel: &sig_kernel,
                wake_cv: &sig_cv,
                spin_iters: 0,
                kernel_calls: 0,
            };
            for r in 1..=ROUNDS {
                while sig_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                while !matches!(
                    sig_guest.atomic_compare_exchange_u32(MUTEX_ADDR, 0, signaler_tag),
                    Some(Ok(_))
                ) {
                    std::hint::spin_loop();
                }
                sig_table.condvar_signal(&mut sig_guest, &mut hooks, signaler, CV_ADDR, 1);
                if !matches!(
                    sig_guest.atomic_compare_exchange_u32(MUTEX_ADDR, signaler_tag, 0),
                    Some(Ok(_))
                ) {
                    sig_table.arbitrate_unlock(&mut sig_guest, &mut hooks, signaler, MUTEX_ADDR);
                }
                sig_done.store(r, Ordering::Release);
            }
        });

        let t_table = Arc::clone(&sync_table);
        let t_kernel = Arc::clone(&kernel);
        let t_cv = Arc::clone(&wake_cv);
        let t_ready = Arc::clone(&round_ready);
        let t_done = Arc::clone(&timeout_done);
        let t_gen = Arc::clone(&expected_gen);
        let t_thread = std::thread::spawn(move || {
            let mut hooks = LockedKernelHooks {
                kernel: &t_kernel,
                wake_cv: &t_cv,
                spin_iters: 0,
                kernel_calls: 0,
            };
            for r in 1..=ROUNDS {
                while t_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                let target_gen = t_gen.load(Ordering::Acquire);
                while t_table.current_wake_gen(waiter) < target_gen {
                    std::hint::spin_loop();
                }
                if r % 3 == 0 {
                    std::thread::yield_now();
                }
                let _ = t_table.try_timeout_for_generation(&mut hooks, waiter, target_gen);
                t_done.store(r, Ordering::Release);
            }
        });

        for r in 1..=ROUNDS {
            assert!(s_guest.atomic_store_u32(MUTEX_ADDR, waiter_tag));
            assert!(s_guest.atomic_store_u32(CV_ADDR, 0));
            let next_gen = sync_table.current_wake_gen(waiter) + 1;
            expected_gen.store(next_gen, Ordering::Release);
            round_ready.store(r, Ordering::Release);
            while waiter_done.load(Ordering::Acquire) < r
                || signaler_done.load(Ordering::Acquire) < r
                || timeout_done.load(Ordering::Acquire) < r
            {
                std::hint::spin_loop();
            }
            let code = waiter_outcome.load(Ordering::Acquire);
            if code == 0 {
                assert_eq!(
                    guest.atomic_load_u32(MUTEX_ADDR),
                    Some(waiter_tag),
                    "signaled waiter must own mutex on round {r}"
                );
            } else {
                assert_eq!(code, timed_out_code(), "unexpected result on round {r}");
                assert_eq!(
                    guest.atomic_load_u32(MUTEX_ADDR),
                    Some(0),
                    "timed-out waiter must leave mutex unlocked on round {r}"
                );
            }
        }
        w_thread.join().expect("cv waiter finished");
        sig_thread.join().expect("cv signaler finished");
        t_thread.join().expect("cv timeout finished");
        assert_eq!(cv_buckets[cv_bucket].load(Ordering::SeqCst), 0);
    }

    /// Concurrent `0x1A` unboosted shard-drop + `svcSetThreadPriority` + `0x1B`
    /// unlock stress test: verifies `owner` is never left permanently boosted
    /// across any interleaving of priority raises and unlocks.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn arbitrate_lock_unboosted_shard_drop_concurrent_prio_raise_and_unlock() {
        const MUTEX_ADDR: u64 = 0x7000;
        const ROUNDS: u32 = 500;

        let mut caps = KProcessCapabilities::default();
        caps.svc_access_mask.fill(0xFF);
        caps.allowed_thread_prios_mask = u64::MAX;

        let mut k = KernelContext::new(4);
        let pid = k.create_process(1, "pi_race", caps).unwrap();
        let owner = k.create_thread(pid, "owner", 0, 0, 0, 40, 0);
        let waiter = k.create_thread(pid, "waiter", 0, 0, 0, 44, 1);
        k.start_thread(owner);
        k.start_thread(waiter);
        let owner_tag =
            u32::from_ne_bytes(k.generate_thread_handle(pid, owner).unwrap().to_ne_bytes());
        let waiter_tag =
            u32::from_ne_bytes(k.generate_thread_handle(pid, waiter).unwrap().to_ne_bytes());
        let sync_table = k.sync_table();
        let kernel = Arc::new(parking_lot::Mutex::new(k));
        let wake_cv = Arc::new(parking_lot::Condvar::new());
        let guest = AtomicPairGuest::new(MUTEX_ADDR, owner_tag | MUTEX_HAS_LISTENERS_MASK, 0);

        let round_ready = Arc::new(AtomicU32::new(0));
        let waiter_done = Arc::new(AtomicU32::new(0));
        let booster_done = Arc::new(AtomicU32::new(0));
        let unlocker_done = Arc::new(AtomicU32::new(0));

        let w_table = Arc::clone(&sync_table);
        let w_kernel = Arc::clone(&kernel);
        let w_cv = Arc::clone(&wake_cv);
        let w_guest = guest.clone();
        let w_ready = Arc::clone(&round_ready);
        let w_done = Arc::clone(&waiter_done);
        let w_thread = std::thread::spawn(move || {
            for r in 1..=ROUNDS {
                while w_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                let mut hooks = LockedKernelHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    spin_iters: if r % 2 == 0 { 16 } else { 0 },
                    kernel_calls: 0,
                };
                let blocked = w_table.arbitrate_lock(
                    &w_guest, &mut hooks, waiter, owner_tag, MUTEX_ADDR, waiter_tag,
                );
                if blocked {
                    wait_until_runnable(&w_kernel, &w_cv, waiter);
                }
                w_done.store(r, Ordering::Release);
            }
        });

        let b_kernel = Arc::clone(&kernel);
        let b_ready = Arc::clone(&round_ready);
        let b_done = Arc::clone(&booster_done);
        let b_thread = std::thread::spawn(move || {
            for r in 1..=ROUNDS {
                while b_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                if r % 3 == 0 {
                    std::thread::yield_now();
                }
                let mut reg_guest = RegsGuest([u64::from(waiter_tag), 20, 0, 0, 0, 0, 0, 0]);
                b_kernel
                    .lock()
                    .handle_svc(
                        crate::kernel::svc::SET_THREAD_PRIORITY,
                        &mut reg_guest,
                        owner,
                    )
                    .unwrap();
                assert_eq!(reg_guest.0[0], 0);
                b_done.store(r, Ordering::Release);
            }
        });

        let u_table = Arc::clone(&sync_table);
        let u_kernel = Arc::clone(&kernel);
        let u_cv = Arc::clone(&wake_cv);
        let mut u_guest = guest.clone();
        let u_ready = Arc::clone(&round_ready);
        let u_done = Arc::clone(&unlocker_done);
        let u_thread = std::thread::spawn(move || {
            let mut hooks = LockedKernelHooks {
                kernel: &u_kernel,
                wake_cv: &u_cv,
                spin_iters: 0,
                kernel_calls: 0,
            };
            for r in 1..=ROUNDS {
                while u_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                if r % 2 == 1 {
                    std::thread::yield_now();
                }
                u_table.arbitrate_unlock(&mut u_guest, &mut hooks, owner, MUTEX_ADDR);
                u_done.store(r, Ordering::Release);
            }
        });

        let mut m_guest = guest;
        for r in 1..=ROUNDS {
            {
                let mut reg_guest = RegsGuest([u64::from(waiter_tag), 44, 0, 0, 0, 0, 0, 0]);
                kernel
                    .lock()
                    .handle_svc(
                        crate::kernel::svc::SET_THREAD_PRIORITY,
                        &mut reg_guest,
                        owner,
                    )
                    .unwrap();
            }
            assert!(m_guest.atomic_store_u32(MUTEX_ADDR, owner_tag | MUTEX_HAS_LISTENERS_MASK));
            round_ready.store(r, Ordering::Release);
            while waiter_done.load(Ordering::Acquire) < r
                || booster_done.load(Ordering::Acquire) < r
                || unlocker_done.load(Ordering::Acquire) < r
            {
                std::hint::spin_loop();
            }
            let k_guard = kernel.lock();
            assert!(k_guard.thread(waiter).unwrap().is_runnable());
            assert_eq!(
                k_guard.thread(owner).unwrap().priority,
                40,
                "owner must never remain permanently boosted after unlock on round {r}"
            );
            assert_eq!(
                sync_table.slot(owner).load_priorities(Ordering::SeqCst).0,
                40,
                "mirrored owner priority must match base 40 after unlock on round {r}"
            );
        }
        w_thread.join().expect("pi waiter finished");
        b_thread.join().expect("pi booster finished");
        u_thread.join().expect("pi unlocker finished");
    }

    /// Regression test for the Wave 21.62 P0 deadlock/corruption bug:
    /// `advance_wake_gen` is the single atomic release point for spinning
    /// pre-kernel waiters, so `pop_mutex_handoff` / `arbiter_signal` MUST
    /// publish `wait_state = WAIT_STATE_NONE`, `waiting_owner = 0`, and
    /// `guest.atomic_store_u32(mutex, word)` strictly BEFORE `advance_wake_gen`.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn waker_publishes_mutex_word_and_clears_wait_state_before_releasing_waiter() {
        use super::{WAIT_STATE_MUTEX, WAIT_STATE_NONE};
        use crate::threading::ThreadId;
        use parking_lot::{Condvar, Mutex};
        use std::sync::atomic::AtomicBool;

        const MUTEX_ADDR: u64 = 0x5000_2000;
        // Choose a second address on a distinct shard (`sync_shard_index` differs).
        const ARB2_ADDR: u64 = 0x5000_2040;
        const ROUNDS: u32 = 200;

        #[derive(Clone)]
        struct DualShardGuest {
            words: Arc<[AtomicU32; 2]>,
        }
        impl DualShardGuest {
            fn new(w0: u32, w1: u32) -> Self {
                Self {
                    words: Arc::new([AtomicU32::new(w0), AtomicU32::new(w1)]),
                }
            }
            fn word(&self, addr: u64) -> Option<&AtomicU32> {
                match addr {
                    MUTEX_ADDR => Some(&self.words[0]),
                    ARB2_ADDR => Some(&self.words[1]),
                    _ => None,
                }
            }
        }
        impl GuestContext for DualShardGuest {
            fn read_register(&self, _index: usize) -> u64 {
                0
            }
            fn write_register(&mut self, _index: usize, _value: u64) {}
            fn read_memory(&self, address: u64, len: usize) -> Vec<u8> {
                let mut out = vec![0u8; len];
                if len == 4 {
                    if let Some(w) = self.word(address) {
                        out.copy_from_slice(&w.load(Ordering::Acquire).to_le_bytes());
                    }
                }
                out
            }
            fn write_memory(&mut self, address: u64, data: &[u8]) {
                if data.len() == 4 {
                    if let Some(w) = self.word(address) {
                        w.store(
                            u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
                            Ordering::Release,
                        );
                    }
                }
            }
            fn atomic_load_u32(&self, address: u64) -> Option<u32> {
                self.word(address).map(|w| w.load(Ordering::Acquire))
            }
            fn atomic_store_u32(&mut self, address: u64, value: u32) -> bool {
                self.word(address).is_some_and(|w| {
                    w.store(value, Ordering::Release);
                    true
                })
            }
            fn atomic_compare_exchange_u32(
                &mut self,
                address: u64,
                current: u32,
                new: u32,
            ) -> Option<Result<u32, u32>> {
                self.word(address)
                    .map(|w| w.compare_exchange(current, new, Ordering::AcqRel, Ordering::Acquire))
            }
        }

        // Part 1 helper: Deterministic check via custom `GuestContext` on `arbitrate_unlock`
        // proving `guest.atomic_store_u32(MUTEX_ADDR, waiter_tag)` runs BEFORE
        // `advance_wake_gen(waiter)` and AFTER `wait_state = WAIT_STATE_NONE`.
        struct OrderCheckGuest {
            inner: DualShardGuest,
            sync_table: Arc<SyncTable>,
            waiter: ThreadId,
            expected_gen: u64,
            expected_word: u32,
            saw_store: Arc<AtomicBool>,
        }
        impl GuestContext for OrderCheckGuest {
            fn read_register(&self, _index: usize) -> u64 {
                0
            }
            fn write_register(&mut self, _index: usize, _value: u64) {}
            fn read_memory(&self, addr: u64, len: usize) -> Vec<u8> {
                self.inner.read_memory(addr, len)
            }
            fn write_memory(&mut self, addr: u64, data: &[u8]) {
                self.inner.write_memory(addr, data);
            }
            fn atomic_load_u32(&self, addr: u64) -> Option<u32> {
                self.inner.atomic_load_u32(addr)
            }
            fn atomic_store_u32(&mut self, addr: u64, val: u32) -> bool {
                if addr == MUTEX_ADDR {
                    assert_eq!(val, self.expected_word);
                    assert_eq!(
                        self.sync_table.current_wake_gen(self.waiter),
                        self.expected_gen,
                        "guest mutex store must execute BEFORE advance_wake_gen releases waiter"
                    );
                    assert_eq!(
                        self.sync_table
                            .slot(self.waiter)
                            .wait_state
                            .load(Ordering::Acquire),
                        WAIT_STATE_NONE,
                        "wait_state must be WAIT_STATE_NONE BEFORE advance_wake_gen"
                    );
                    assert_eq!(
                        self.sync_table
                            .slot(self.waiter)
                            .waiting_owner
                            .load(Ordering::Acquire),
                        0,
                        "waiting_owner must be 0 BEFORE advance_wake_gen"
                    );
                    self.saw_store.store(true, Ordering::Release);
                }
                self.inner.atomic_store_u32(addr, val)
            }
            fn atomic_compare_exchange_u32(
                &mut self,
                addr: u64,
                expected: u32,
                desired: u32,
            ) -> Option<Result<u32, u32>> {
                self.inner
                    .atomic_compare_exchange_u32(addr, expected, desired)
            }
        }

        assert_ne!(sync_shard_index(MUTEX_ADDR), sync_shard_index(ARB2_ADDR));

        let kernel = Arc::new(Mutex::new(KernelContext::new(4)));
        let (owner, waiter, owner_tag, waiter_tag) = {
            let mut k = kernel.lock();
            let mut caps = KProcessCapabilities::default();
            caps.svc_access_mask.fill(0xFF);
            caps.allowed_thread_prios_mask = u64::MAX;
            let pid = k.create_process(1, "w21_62_1_reg", caps).unwrap();
            let owner = k.create_thread(pid, "owner", 0, 0, 0, 40, 0);
            let waiter = k.create_thread(pid, "waiter", 0, 0, 0, 44, 1);
            k.start_thread(owner);
            k.start_thread(waiter);
            let o_tag =
                u32::from_ne_bytes(k.generate_thread_handle(pid, owner).unwrap().to_ne_bytes());
            let w_tag =
                u32::from_ne_bytes(k.generate_thread_handle(pid, waiter).unwrap().to_ne_bytes());
            (owner, waiter, o_tag, w_tag)
        };
        let sync_table = kernel.lock().sync_table();
        let wake_cv = Arc::new(Condvar::new());

        let guest = DualShardGuest::new(owner_tag | MUTEX_HAS_LISTENERS_MASK, 0);
        // Enqueue `waiter` on `MUTEX_ADDR` by running unboosted `0x1A` while
        // `owner` holds it (`spin_iters = 0` so it blocks deterministically).
        let g_wait = guest.clone();
        let mut hooks_wait = LockedKernelHooks {
            kernel: &kernel,
            wake_cv: &wake_cv,
            spin_iters: 0,
            kernel_calls: 0,
        };
        assert!(sync_table.arbitrate_lock(
            &g_wait,
            &mut hooks_wait,
            waiter,
            owner_tag,
            MUTEX_ADDR,
            waiter_tag,
        ));
        let wait_gen_before = sync_table.current_wake_gen(waiter);
        let saw_store = Arc::new(AtomicBool::new(false));
        let mut check_guest = OrderCheckGuest {
            inner: guest.clone(),
            sync_table: Arc::clone(&sync_table),
            waiter,
            expected_gen: wait_gen_before,
            expected_word: waiter_tag,
            saw_store: Arc::clone(&saw_store),
        };
        let mut hooks_unlock = LockedKernelHooks {
            kernel: &kernel,
            wake_cv: &wake_cv,
            spin_iters: 0,
            kernel_calls: 0,
        };
        sync_table.arbitrate_unlock(&mut check_guest, &mut hooks_unlock, owner, MUTEX_ADDR);
        assert!(saw_store.load(Ordering::Acquire));
        assert_eq!(sync_table.current_wake_gen(waiter), wait_gen_before + 1);
        assert_eq!(guest.atomic_load_u32(MUTEX_ADDR), Some(waiter_tag));

        // Part 2: 200-round concurrent pre-kernel spin stress where `waiter`
        // immediately verifies `*MUTEX_ADDR == waiter_tag`, unlocks it, enters
        // a timed `0x34` wait on a second shard `ARB2_ADDR`, and verifies
        // `try_timeout_for_generation` never loses `wait_state`.
        let round_ready = Arc::new(AtomicU32::new(0));
        let waiter_on_arb2 = Arc::new(AtomicU32::new(0));
        let round_done = Arc::new(AtomicU32::new(0));
        let arb_guest = DualShardGuest::new(0, 0);

        let w_table = Arc::clone(&sync_table);
        let w_kernel = Arc::clone(&kernel);
        let w_cv = Arc::clone(&wake_cv);
        let mut w_guest = arb_guest.clone();
        let w_ready = Arc::clone(&round_ready);
        let w_arb2 = Arc::clone(&waiter_on_arb2);
        let w_done = Arc::clone(&round_done);
        let w_thread = std::thread::spawn(move || {
            for r in 1..=ROUNDS {
                while w_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                let mut hooks = LockedKernelHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    spin_iters: 32,
                    kernel_calls: 0,
                };
                let blocked = w_table.arbitrate_lock(
                    &w_guest, &mut hooks, waiter, owner_tag, MUTEX_ADDR, waiter_tag,
                );
                if blocked {
                    let mut guard = w_kernel.lock();
                    while !guard.thread(waiter).unwrap().is_runnable() {
                        w_cv.wait(&mut guard);
                    }
                }
                assert_eq!(
                    w_guest.atomic_load_u32(MUTEX_ADDR),
                    Some(waiter_tag),
                    "mutex word must already hold waiter_tag when 0x1A returns on round {r}"
                );
                assert!(w_guest.atomic_store_u32(MUTEX_ADDR, 0));

                // Immediately enter a timed `0x34` wait on distinct shard `ARB2_ADDR`.
                let mut hooks2 = LockedKernelHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    spin_iters: 0,
                    kernel_calls: 0,
                };
                let outcome = w_table.arbiter_wait(
                    &mut w_guest,
                    &mut hooks2,
                    waiter,
                    ArbiterWaitRequest {
                        address: ARB2_ADDR,
                        arb_type: 2, // WaitIfEqual
                        raw_value: 0,
                        timeout: 1_000_000,
                    },
                );
                assert!(outcome.blocked);
                w_arb2.store(r, Ordering::Release);
                {
                    let mut guard = w_kernel.lock();
                    while !guard.thread(waiter).unwrap().is_runnable() {
                        w_cv.wait(&mut guard);
                    }
                }
                w_done.store(r, Ordering::Release);
            }
        });

        let mut u_guest = arb_guest;
        let mut u_hooks = LockedKernelHooks {
            kernel: &kernel,
            wake_cv: &wake_cv,
            spin_iters: 0,
            kernel_calls: 0,
        };
        for r in 1..=ROUNDS {
            assert!(u_guest.atomic_store_u32(MUTEX_ADDR, owner_tag | MUTEX_HAS_LISTENERS_MASK));
            round_ready.store(r, Ordering::Release);
            while sync_table.slot(waiter).wait_state.load(Ordering::Acquire) != WAIT_STATE_MUTEX {
                std::hint::spin_loop();
            }
            sync_table.arbitrate_unlock(&mut u_guest, &mut u_hooks, owner, MUTEX_ADDR);
            while waiter_on_arb2.load(Ordering::Acquire) < r {
                std::hint::spin_loop();
            }
            let arb_gen = sync_table.current_wake_gen(waiter);
            assert_eq!(
                sync_table.try_timeout_for_generation(&mut u_hooks, waiter, arb_gen),
                Some(true),
                "second sharded wait on ARB2_ADDR must never lose its wait_state/timeout on round {r}"
            );
            while round_done.load(Ordering::Acquire) < r {
                std::hint::spin_loop();
            }
        }
        w_thread.join().expect("regression waiter finished");
    }

    /// Verifies `try_finish_pre_kernel_wait` extends its spin budget once by
    /// `pre_kernel_transit_bonus_iters()` when a `WAIT_STATE_CONDVAR` wait
    /// observes `wait_state` transition to `WAIT_STATE_TRANSIT` or
    /// `WAIT_STATE_CONDVAR_MUTEX`, while still aborting immediately on
    /// `should_abort_pre_kernel_spin()` and reporting spin misses cleanly.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn pre_kernel_condvar_transit_bonus_extends_spin_once_and_respects_abort() {
        use super::{
            BS_IN_KERNEL, BS_PRE_BLOCK, BS_WOKEN_PRE, ThreadSyncSlot, WAIT_OPT_ALLOW_SPIN,
            WAIT_OPT_CONDVAR, WAIT_STATE_CONDVAR, WAIT_STATE_CONDVAR_MUTEX, WAIT_STATE_NONE,
            WAIT_STATE_TRANSIT, pack_block_state,
        };
        use std::cell::Cell;

        struct ScriptedTransitHooks<'a> {
            slot: &'a ThreadSyncSlot,
            wait_gen: u64,
            base_iters: u32,
            bonus_iters: u32,
            transit_at_poll: Option<u32>,
            transit_state: u8,
            wake_at_poll: Option<u32>,
            abort_at_poll: Option<u32>,
            polls: Cell<u32>,
            bonus_queries: Cell<u32>,
            wakes: u32,
            misses: u32,
        }

        impl KernelSyncHooks for ScriptedTransitHooks<'_> {
            fn with_kernel(&mut self, _f: impl FnOnce(&mut KernelContext)) {}
            fn pre_kernel_spin_iters(&self) -> u32 {
                self.base_iters
            }
            fn pre_kernel_transit_bonus_iters(&self) -> u32 {
                self.bonus_queries.set(self.bonus_queries.get() + 1);
                self.bonus_iters
            }
            fn should_abort_pre_kernel_spin(&self) -> bool {
                let p = self.polls.get() + 1;
                self.polls.set(p);
                if self.transit_at_poll == Some(p) {
                    self.slot
                        .wait_state
                        .store(self.transit_state, Ordering::Release);
                }
                if self.wake_at_poll == Some(p) {
                    self.slot.pending_wake_result.store(0, Ordering::Release);
                    self.slot
                        .wait_state
                        .store(WAIT_STATE_NONE, Ordering::Release);
                    self.slot.block_state.store(
                        pack_block_state(self.wait_gen, BS_WOKEN_PRE),
                        Ordering::Release,
                    );
                }
                self.abort_at_poll.is_some_and(|limit| p >= limit)
            }
            fn on_pre_kernel_wake(&mut self) {
                self.wakes += 1;
            }
            fn on_pre_kernel_spin_miss(&mut self) {
                self.misses += 1;
            }
        }

        let dummy_table = SyncTable::new(new_test_buckets(), new_test_buckets());
        let opts = WAIT_OPT_ALLOW_SPIN | WAIT_OPT_CONDVAR;

        // 1. Without transit, spin stops at `base_iters` and records a miss.
        let slot = ThreadSyncSlot::new();
        let gen1 = 10u64;
        slot.wait_state.store(WAIT_STATE_CONDVAR, Ordering::Release);
        slot.block_state
            .store(pack_block_state(gen1, BS_PRE_BLOCK), Ordering::Release);
        let mut h1 = ScriptedTransitHooks {
            slot: &slot,
            wait_gen: gen1,
            base_iters: 4,
            bonus_iters: 12,
            transit_at_poll: None,
            transit_state: WAIT_STATE_CONDVAR_MUTEX,
            wake_at_poll: None,
            abort_at_poll: None,
            polls: Cell::new(0),
            bonus_queries: Cell::new(0),
            wakes: 0,
            misses: 0,
        };
        assert_eq!(
            slot.try_finish_pre_kernel_wait(&dummy_table, &mut h1, 1, gen1, opts),
            None
        );
        assert_eq!(h1.polls.get(), 4);
        assert_eq!(h1.bonus_queries.get(), 0);
        assert_eq!(h1.wakes, 0);
        assert_eq!(h1.misses, 1);
        assert_eq!(
            slot.block_state.load(Ordering::Acquire),
            pack_block_state(gen1, BS_IN_KERNEL)
        );

        // 2. Transition `WAIT_STATE_CONDVAR -> WAIT_STATE_CONDVAR_MUTEX` on poll 3
        // extends budget once by `bonus_iters` (12), catching a wake at poll 10.
        let gen2 = 11u64;
        slot.wait_state.store(WAIT_STATE_CONDVAR, Ordering::Release);
        slot.block_state
            .store(pack_block_state(gen2, BS_PRE_BLOCK), Ordering::Release);
        let mut h2 = ScriptedTransitHooks {
            slot: &slot,
            wait_gen: gen2,
            base_iters: 4,
            bonus_iters: 12,
            transit_at_poll: Some(3),
            transit_state: WAIT_STATE_CONDVAR_MUTEX,
            wake_at_poll: Some(10),
            abort_at_poll: None,
            polls: Cell::new(0),
            bonus_queries: Cell::new(0),
            wakes: 0,
            misses: 0,
        };
        assert_eq!(
            slot.try_finish_pre_kernel_wait(&dummy_table, &mut h2, 1, gen2, opts),
            Some(0)
        );
        assert_eq!(h2.polls.get(), 10);
        assert_eq!(
            h2.bonus_queries.get(),
            1,
            "transit bonus is granted at most once"
        );
        assert_eq!(h2.wakes, 1);
        assert_eq!(h2.misses, 0);

        // 3. Transition to `WAIT_STATE_TRANSIT` grants bonus once, and
        // `should_abort_pre_kernel_spin()` still aborts immediately.
        let gen3 = 12u64;
        slot.wait_state.store(WAIT_STATE_CONDVAR, Ordering::Release);
        slot.block_state
            .store(pack_block_state(gen3, BS_PRE_BLOCK), Ordering::Release);
        let mut h3 = ScriptedTransitHooks {
            slot: &slot,
            wait_gen: gen3,
            base_iters: 4,
            bonus_iters: 32,
            transit_at_poll: Some(2),
            transit_state: WAIT_STATE_TRANSIT,
            wake_at_poll: None,
            abort_at_poll: Some(6),
            polls: Cell::new(0),
            bonus_queries: Cell::new(0),
            wakes: 0,
            misses: 0,
        };
        assert_eq!(
            slot.try_finish_pre_kernel_wait(&dummy_table, &mut h3, 1, gen3, opts),
            None
        );
        assert_eq!(h3.polls.get(), 6, "abort stops extended spin immediately");
        assert_eq!(h3.bonus_queries.get(), 1);
        assert_eq!(h3.wakes, 0);
        assert_eq!(h3.misses, 1);
    }

    /// Exercises direct shard-park (`BS_PARKED_SHARD -> BS_WOKEN_SHARD` and
    /// `BS_PARKED_SHARD -> BS_IN_KERNEL` eviction) across `0x34/0x35`,
    /// `0x1C/0x1D/0x1B`, and unboosted `0x1A/0x1B`, plus a 4-thread concurrent
    /// wake + eviction + timeout race stress test.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn shard_park_concurrent_wake_eviction_and_timeout_races() {
        use super::{BS_IN_KERNEL, ShardParkOutcome, ShardParkSlot, ThreadId, pack_block_state};
        use crate::threading::WaitResultSlot;
        use std::sync::atomic::{AtomicBool, AtomicU64};

        const ARB_ADDR: u64 = 0x8000;
        const MUTEX_ADDR: u64 = 0x8040;
        const CV_ADDR: u64 = 0x8044;
        const ROUNDS: u32 = 200;

        struct ParkState {
            parked: AtomicBool,
            evict: AtomicBool,
            thread: std::sync::OnceLock<std::thread::Thread>,
        }

        impl ParkState {
            const fn new() -> Self {
                Self {
                    parked: AtomicBool::new(false),
                    evict: AtomicBool::new(false),
                    thread: std::sync::OnceLock::new(),
                }
            }
            fn unpark(&self) {
                if let Some(h) = self.thread.get() {
                    h.unpark();
                }
            }
        }

        struct ShardParkHooks<'a> {
            kernel: &'a Arc<parking_lot::Mutex<KernelContext>>,
            wake_cv: &'a Arc<parking_lot::Condvar>,
            table: &'a SyncTable,
            check_shard_unlocked: Option<usize>,
            self_park: Option<&'a ParkState>,
            target_park: Option<&'a ParkState>,
            kernel_calls: usize,
            shard_unparks: usize,
            shard_wakes: usize,
            evictions: usize,
        }

        impl KernelSyncHooks for ShardParkHooks<'_> {
            fn with_kernel(&mut self, f: impl FnOnce(&mut KernelContext)) {
                self.kernel_calls += 1;
                let mut k = self.kernel.lock();
                f(&mut k);
                self.wake_cv.notify_all();
            }

            fn unpark_shard_waiter(&mut self, _tid: ThreadId) {
                if let Some(idx) = self.check_shard_unlocked {
                    assert!(
                        self.table.shards[idx].inner.try_lock().is_some(),
                        "unpark_shard_waiter must be called strictly AFTER dropping SyncShard"
                    );
                }
                self.shard_unparks += 1;
                if let Some(p) = self.target_park {
                    p.unpark();
                }
            }

            fn try_direct_shard_park(&mut self, park: &ShardParkSlot<'_>) -> ShardParkOutcome {
                let Some(state) = self.self_park else {
                    return ShardParkOutcome::Fallthrough;
                };
                if state.evict.load(Ordering::SeqCst) || !park.pi_still_unboosted_seqcst() {
                    return ShardParkOutcome::Fallthrough;
                }
                state.parked.store(true, Ordering::SeqCst);
                if state.evict.load(Ordering::SeqCst) {
                    state.parked.store(false, Ordering::SeqCst);
                    return ShardParkOutcome::Fallthrough;
                }
                if let Err(woken_pre) = park.try_enter_parked() {
                    state.parked.store(false, Ordering::SeqCst);
                    return if woken_pre {
                        ShardParkOutcome::Woken
                    } else {
                        ShardParkOutcome::Fallthrough
                    };
                }
                loop {
                    if !park.is_still_parked_seqcst() {
                        state.parked.store(false, Ordering::SeqCst);
                        self.shard_wakes += 1;
                        return ShardParkOutcome::Woken;
                    }
                    if state.evict.load(Ordering::SeqCst) || !park.pi_still_unboosted_seqcst() {
                        break;
                    }
                    std::thread::park();
                }
                let evicted = park.try_evict_to_kernel();
                state.parked.store(false, Ordering::SeqCst);
                if evicted {
                    self.evictions += 1;
                    ShardParkOutcome::Evicted
                } else {
                    self.shard_wakes += 1;
                    ShardParkOutcome::Woken
                }
            }
        }

        let mut k = KernelContext::new(4);
        let pid = k
            .create_process(1, "shard_park", KProcessCapabilities::default())
            .unwrap();
        let owner = k.create_thread(pid, "owner", 0, 0, 0, 40, 0);
        let waiter = k.create_thread(pid, "waiter", 0, 0, 0, 44, 1);
        k.start_thread(owner);
        k.start_thread(waiter);
        let waiter_slot = Arc::new(WaitResultSlot::new());
        k.attach_wait_result_slot(waiter, Arc::clone(&waiter_slot));
        let owner_tag =
            u32::from_ne_bytes(k.generate_thread_handle(pid, owner).unwrap().to_ne_bytes());
        let waiter_tag =
            u32::from_ne_bytes(k.generate_thread_handle(pid, waiter).unwrap().to_ne_bytes());
        let sync_table = k.sync_table();
        let arbiter_buckets = k.arbiter_bucket_counts();
        let arb_bucket = arbiter_bucket_index(ARB_ADDR);
        let kernel = Arc::new(parking_lot::Mutex::new(k));
        let wake_cv = Arc::new(parking_lot::Condvar::new());

        // 1. Deterministic `0x34 <-> 0x35`, `0x1C -> 0x1D -> 0x1B`, and unboosted
        //    `0x1A <-> 0x1B` direct `BS_PARKED_SHARD -> BS_WOKEN_SHARD` wakes:
        //    ZERO `KernelContext` locks on both waiter and waker!
        let arb_guest = AtomicPairGuest::new(ARB_ADDR, 0, 0);
        let park_state = Arc::new(ParkState::new());
        {
            let w_table = Arc::clone(&sync_table);
            let w_kernel = Arc::clone(&kernel);
            let w_cv = Arc::clone(&wake_cv);
            let w_park = Arc::clone(&park_state);
            let mut w_guest = arb_guest.clone();
            let handle = std::thread::spawn(move || {
                let _ = w_park.thread.set(std::thread::current());
                let mut hooks = ShardParkHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    table: &w_table,
                    check_shard_unlocked: None,
                    self_park: Some(&w_park),
                    target_park: None,
                    kernel_calls: 0,
                    shard_unparks: 0,
                    shard_wakes: 0,
                    evictions: 0,
                };
                let out = w_table.arbiter_wait(
                    &mut w_guest,
                    &mut hooks,
                    waiter,
                    ArbiterWaitRequest {
                        address: ARB_ADDR,
                        arb_type: 2,
                        raw_value: 0,
                        timeout: -1,
                    },
                );
                (out, hooks.kernel_calls, hooks.shard_wakes)
            });
            while !park_state.parked.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            // Wait until `block_state` has entered `BS_PARKED_SHARD`.
            while sync_table.slot(waiter).block_state.load(Ordering::Acquire) & super::BS_TAG_MASK
                != super::BS_PARKED_SHARD
            {
                std::thread::yield_now();
            }
            let mut s_guest = arb_guest.clone();
            assert!(s_guest.atomic_store_u32(ARB_ADDR, 1));
            let mut s_hooks = ShardParkHooks {
                kernel: &kernel,
                wake_cv: &wake_cv,
                table: &sync_table,
                check_shard_unlocked: Some(sync_shard_index(ARB_ADDR)),
                self_park: None,
                target_park: Some(&park_state),
                kernel_calls: 0,
                shard_unparks: 0,
                shard_wakes: 0,
                evictions: 0,
            };
            assert_eq!(
                sync_table.arbiter_signal(&mut s_guest, &mut s_hooks, ARB_ADDR, 0, 0, 1),
                0
            );
            let (out, w_kcalls, w_swakes) = handle.join().expect("arb shard-park waiter");
            assert_eq!(
                out,
                ArbiterWaitOutcome {
                    result_x0: 0,
                    blocked: false,
                    wait_gen: 0,
                }
            );
            assert_eq!(
                w_kcalls, 0,
                "0x34 shard-park waiter must skip KernelContext"
            );
            assert_eq!(
                s_hooks.kernel_calls, 0,
                "0x35 waker of shard-parked waiter must skip KernelContext"
            );
            assert_eq!(s_hooks.shard_unparks, 1);
            assert_eq!(w_swakes, 1);
            assert_eq!(arbiter_buckets[arb_bucket].load(Ordering::SeqCst), 0);
        }

        // Unboosted `0x1A <-> 0x1B` direct shard-park with zero kernel locks.
        let mutex_guest = AtomicPairGuest::new(MUTEX_ADDR, owner_tag | MUTEX_HAS_LISTENERS_MASK, 0);
        let park_state_1a = Arc::new(ParkState::new());
        {
            let w_table = Arc::clone(&sync_table);
            let w_kernel = Arc::clone(&kernel);
            let w_cv = Arc::clone(&wake_cv);
            let w_park = Arc::clone(&park_state_1a);
            let w_guest = mutex_guest.clone();
            let handle = std::thread::spawn(move || {
                let _ = w_park.thread.set(std::thread::current());
                let mut hooks = ShardParkHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    table: &w_table,
                    check_shard_unlocked: None,
                    self_park: Some(&w_park),
                    target_park: None,
                    kernel_calls: 0,
                    shard_unparks: 0,
                    shard_wakes: 0,
                    evictions: 0,
                };
                let blocked = w_table.arbitrate_lock(
                    &w_guest, &mut hooks, waiter, owner_tag, MUTEX_ADDR, waiter_tag,
                );
                (blocked, hooks.kernel_calls, hooks.shard_wakes)
            });
            while sync_table.slot(waiter).block_state.load(Ordering::Acquire) & super::BS_TAG_MASK
                != super::BS_PARKED_SHARD
            {
                std::thread::yield_now();
            }
            let mut u_guest = mutex_guest.clone();
            let mut u_hooks = ShardParkHooks {
                kernel: &kernel,
                wake_cv: &wake_cv,
                table: &sync_table,
                check_shard_unlocked: Some(sync_shard_index(MUTEX_ADDR)),
                self_park: None,
                target_park: Some(&park_state_1a),
                kernel_calls: 0,
                shard_unparks: 0,
                shard_wakes: 0,
                evictions: 0,
            };
            sync_table.arbitrate_unlock(&mut u_guest, &mut u_hooks, owner, MUTEX_ADDR);
            let (blocked, w_kcalls, w_swakes) = handle.join().expect("1a shard-park waiter");
            assert!(!blocked);
            assert_eq!(w_kcalls, 0);
            assert_eq!(u_hooks.kernel_calls, 0);
            assert_eq!(u_hooks.shard_unparks, 1);
            assert_eq!(w_swakes, 1);
            assert_eq!(mutex_guest.atomic_load_u32(MUTEX_ADDR), Some(waiter_tag));
        }

        // `0x1C -> 0x1D (held mutex) -> 0x1B` direct shard-park with zero kernel locks.
        let cv_guest = AtomicPairGuest::new(MUTEX_ADDR, waiter_tag, 0);
        let condvar_park_state = Arc::new(ParkState::new());
        {
            let w_table = Arc::clone(&sync_table);
            let w_kernel = Arc::clone(&kernel);
            let w_cv = Arc::clone(&wake_cv);
            let w_park = Arc::clone(&condvar_park_state);
            let mut w_guest = cv_guest.clone();
            let handle = std::thread::spawn(move || {
                let _ = w_park.thread.set(std::thread::current());
                let mut hooks = ShardParkHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    table: &w_table,
                    check_shard_unlocked: None,
                    self_park: Some(&w_park),
                    target_park: None,
                    kernel_calls: 0,
                    shard_unparks: 0,
                    shard_wakes: 0,
                    evictions: 0,
                };
                let out = w_table.condvar_wait(
                    &mut w_guest,
                    &mut hooks,
                    waiter,
                    CondVarWaitRequest {
                        mutex: MUTEX_ADDR,
                        cond_var: CV_ADDR,
                        tag: waiter_tag,
                        timeout: -1,
                    },
                );
                (out, hooks.kernel_calls, hooks.shard_wakes)
            });
            while sync_table.slot(waiter).block_state.load(Ordering::Acquire) & super::BS_TAG_MASK
                != super::BS_PARKED_SHARD
            {
                std::thread::yield_now();
            }
            let mut s_guest = cv_guest.clone();
            assert!(s_guest.atomic_store_u32(MUTEX_ADDR, owner_tag));
            let mut s_hooks = ShardParkHooks {
                kernel: &kernel,
                wake_cv: &wake_cv,
                table: &sync_table,
                check_shard_unlocked: Some(sync_shard_index(MUTEX_ADDR)),
                self_park: None,
                target_park: Some(&condvar_park_state),
                kernel_calls: 0,
                shard_unparks: 0,
                shard_wakes: 0,
                evictions: 0,
            };
            sync_table.condvar_signal(&mut s_guest, &mut s_hooks, owner, CV_ADDR, 1);
            assert_eq!(s_hooks.kernel_calls, 0);
            assert_eq!(s_hooks.shard_unparks, 0);
            sync_table.arbitrate_unlock(&mut s_guest, &mut s_hooks, owner, MUTEX_ADDR);
            let (out, w_kcalls, w_swakes) = handle.join().expect("1c shard-park waiter");
            assert_eq!(out.result_x0, 0);
            assert!(!out.blocked);
            assert_eq!(w_kcalls, 0);
            assert_eq!(s_hooks.kernel_calls, 0);
            assert_eq!(s_hooks.shard_unparks, 1);
            assert_eq!(w_swakes, 1);
            assert_eq!(cv_guest.atomic_load_u32(MUTEX_ADDR), Some(waiter_tag));
        }

        // 2. Deterministic eviction (`BS_PARKED_SHARD -> BS_IN_KERNEL`) then wake via kernel.
        let park_state_ev = Arc::new(ParkState::new());
        {
            assert!(arb_guest.clone().atomic_store_u32(ARB_ADDR, 0));
            let w_table = Arc::clone(&sync_table);
            let w_kernel = Arc::clone(&kernel);
            let w_cv = Arc::clone(&wake_cv);
            let w_park = Arc::clone(&park_state_ev);
            let mut w_guest = arb_guest.clone();
            let handle = std::thread::spawn(move || {
                let _ = w_park.thread.set(std::thread::current());
                let mut hooks = ShardParkHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    table: &w_table,
                    check_shard_unlocked: None,
                    self_park: Some(&w_park),
                    target_park: None,
                    kernel_calls: 0,
                    shard_unparks: 0,
                    shard_wakes: 0,
                    evictions: 0,
                };
                let out = w_table.arbiter_wait(
                    &mut w_guest,
                    &mut hooks,
                    waiter,
                    ArbiterWaitRequest {
                        address: ARB_ADDR,
                        arb_type: 2,
                        raw_value: 0,
                        timeout: -1,
                    },
                );
                if out.blocked {
                    wait_until_runnable(&w_kernel, &w_cv, waiter);
                }
                (out, hooks.kernel_calls, hooks.evictions)
            });
            while sync_table.slot(waiter).block_state.load(Ordering::Acquire) & super::BS_TAG_MASK
                != super::BS_PARKED_SHARD
            {
                std::thread::yield_now();
            }
            let ev_gen = sync_table.current_wake_gen(waiter);
            park_state_ev.evict.store(true, Ordering::SeqCst);
            park_state_ev.unpark();
            while sync_table.slot(waiter).block_state.load(Ordering::Acquire)
                != pack_block_state(ev_gen, BS_IN_KERNEL)
            {
                std::thread::yield_now();
            }
            while kernel.lock().thread(waiter).unwrap().is_runnable() {
                std::thread::yield_now();
            }
            let mut s_guest = arb_guest;
            assert!(s_guest.atomic_store_u32(ARB_ADDR, 1));
            let mut s_hooks = ShardParkHooks {
                kernel: &kernel,
                wake_cv: &wake_cv,
                table: &sync_table,
                check_shard_unlocked: None,
                self_park: None,
                target_park: Some(&park_state_ev),
                kernel_calls: 0,
                shard_unparks: 0,
                shard_wakes: 0,
                evictions: 0,
            };
            assert_eq!(
                sync_table.arbiter_signal(&mut s_guest, &mut s_hooks, ARB_ADDR, 0, 0, 1),
                0
            );
            let (out, w_kcalls, evictions) = handle.join().expect("evicted waiter");
            assert!(out.blocked);
            assert_eq!(evictions, 1);
            assert_eq!(w_kcalls, 1);
            assert_eq!(s_hooks.kernel_calls, 1);
            assert_eq!(s_hooks.shard_unparks, 0);
        }

        // 3. Concurrent 4-thread stress: `0x34` direct shard-park waiter vs
        //    `0x35` signaler vs evictor vs `try_timeout_for_generation` across 200 rounds.
        let round_ready = Arc::new(AtomicU32::new(0));
        let waiter_done = Arc::new(AtomicU32::new(0));
        let signaler_done = Arc::new(AtomicU32::new(0));
        let evictor_done = Arc::new(AtomicU32::new(0));
        let timeout_done = Arc::new(AtomicU32::new(0));
        let expected_gen = Arc::new(AtomicU64::new(0));
        let stress_park = Arc::new(ParkState::new());
        let stress_guest = AtomicPairGuest::new(ARB_ADDR, 0, 0);

        let w_table = Arc::clone(&sync_table);
        let w_kernel = Arc::clone(&kernel);
        let w_cv = Arc::clone(&wake_cv);
        let w_park = Arc::clone(&stress_park);
        let mut w_guest = stress_guest.clone();
        let w_slot = Arc::clone(&waiter_slot);
        let w_ready = Arc::clone(&round_ready);
        let w_done = Arc::clone(&waiter_done);
        let w_thread = std::thread::spawn(move || {
            let _ = w_park.thread.set(std::thread::current());
            for r in 1..=ROUNDS {
                while w_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                let mut hooks = ShardParkHooks {
                    kernel: &w_kernel,
                    wake_cv: &w_cv,
                    table: &w_table,
                    check_shard_unlocked: None,
                    self_park: Some(&w_park),
                    target_park: None,
                    kernel_calls: 0,
                    shard_unparks: 0,
                    shard_wakes: 0,
                    evictions: 0,
                };
                let out = w_table.arbiter_wait(
                    &mut w_guest,
                    &mut hooks,
                    waiter,
                    ArbiterWaitRequest {
                        address: ARB_ADDR,
                        arb_type: 2,
                        raw_value: 0,
                        timeout: 1_000_000,
                    },
                );
                let code = if out.blocked {
                    wait_until_runnable(&w_kernel, &w_cv, waiter);
                    w_slot.take().map_or(0, |(c, _)| c)
                } else {
                    u32::try_from(out.result_x0).unwrap_or(u32::MAX)
                };
                assert!(
                    code == 0 || code == timed_out_code() || code == invalid_state_code(),
                    "unexpected arbiter shard-park result {code:#x} on round {r}"
                );
                w_done.store(r, Ordering::Release);
            }
        });

        let s_table = Arc::clone(&sync_table);
        let s_kernel = Arc::clone(&kernel);
        let s_cv = Arc::clone(&wake_cv);
        let s_park = Arc::clone(&stress_park);
        let mut s_guest = stress_guest.clone();
        let s_ready = Arc::clone(&round_ready);
        let s_done = Arc::clone(&signaler_done);
        let s_thread = std::thread::spawn(move || {
            let mut hooks = ShardParkHooks {
                kernel: &s_kernel,
                wake_cv: &s_cv,
                table: &s_table,
                check_shard_unlocked: None,
                self_park: None,
                target_park: Some(&s_park),
                kernel_calls: 0,
                shard_unparks: 0,
                shard_wakes: 0,
                evictions: 0,
            };
            for r in 1..=ROUNDS {
                while s_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                if r % 3 == 0 {
                    std::thread::yield_now();
                }
                assert!(s_guest.atomic_store_u32(ARB_ADDR, 1));
                assert_eq!(
                    s_table.arbiter_signal(&mut s_guest, &mut hooks, ARB_ADDR, 0, 0, 1),
                    0
                );
                s_done.store(r, Ordering::Release);
            }
        });

        let e_park = Arc::clone(&stress_park);
        let e_ready = Arc::clone(&round_ready);
        let e_done = Arc::clone(&evictor_done);
        let e_thread = std::thread::spawn(move || {
            for r in 1..=ROUNDS {
                while e_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                if r % 2 == 0 {
                    if r % 4 == 0 {
                        std::thread::yield_now();
                    }
                    e_park.evict.store(true, Ordering::SeqCst);
                    if e_park.parked.load(Ordering::SeqCst) {
                        e_park.unpark();
                    }
                }
                e_done.store(r, Ordering::Release);
            }
        });

        let t_table = Arc::clone(&sync_table);
        let t_kernel = Arc::clone(&kernel);
        let t_cv = Arc::clone(&wake_cv);
        let t_park = Arc::clone(&stress_park);
        let t_ready = Arc::clone(&round_ready);
        let t_done = Arc::clone(&timeout_done);
        let t_gen = Arc::clone(&expected_gen);
        let t_thread = std::thread::spawn(move || {
            let mut hooks = ShardParkHooks {
                kernel: &t_kernel,
                wake_cv: &t_cv,
                table: &t_table,
                check_shard_unlocked: None,
                self_park: None,
                target_park: Some(&t_park),
                kernel_calls: 0,
                shard_unparks: 0,
                shard_wakes: 0,
                evictions: 0,
            };
            for r in 1..=ROUNDS {
                while t_ready.load(Ordering::Acquire) < r {
                    std::hint::spin_loop();
                }
                let target_gen = t_gen.load(Ordering::Acquire);
                if r % 5 == 0 {
                    std::thread::yield_now();
                }
                let _ = t_table.try_timeout_for_generation(&mut hooks, waiter, target_gen);
                t_done.store(r, Ordering::Release);
            }
        });

        let mut m_guest = stress_guest;
        for r in 1..=ROUNDS {
            stress_park.evict.store(false, Ordering::SeqCst);
            assert!(m_guest.atomic_store_u32(ARB_ADDR, 0));
            expected_gen.store(sync_table.current_wake_gen(waiter) + 1, Ordering::Release);
            round_ready.store(r, Ordering::Release);
            while waiter_done.load(Ordering::Acquire) < r
                || signaler_done.load(Ordering::Acquire) < r
                || evictor_done.load(Ordering::Acquire) < r
                || timeout_done.load(Ordering::Acquire) < r
            {
                std::hint::spin_loop();
            }
            assert!(kernel.lock().thread(waiter).unwrap().is_runnable());
            assert_eq!(arbiter_buckets[arb_bucket].load(Ordering::SeqCst), 0);
        }
        w_thread.join().expect("stress waiter");
        s_thread.join().expect("stress signaler");
        e_thread.join().expect("stress evictor");
        t_thread.join().expect("stress timeout");
    }
}
