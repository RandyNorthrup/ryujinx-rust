// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Thread object (scheduling view). A slimmed port of C# `KThread` covering the
//! fields the scheduler needs; the full guest register context is added with CPU
//! integration in Phase 6.

use std::sync::Arc;

use super::ThreadId;
use super::thread_context::KThreadContext;
use super::thread_sched_state::ThreadSchedState;
use super::wait_result::{WaitKind, WaitResultSlot};

/// Lowest (numerically highest) valid priority.
pub const LOWEST_PRIORITY: usize = 63;

/// A schedulable thread.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct KThread {
    /// Scheduler id.
    pub id: ThreadId,
    /// Owning process id (0 for kernel threads).
    pub owner_process_id: u64,
    /// Human-readable name.
    pub name: String,
    /// Current (dynamic) priority.
    pub priority: usize,
    /// Base priority before any inheritance.
    pub base_priority: usize,
    /// Scheduling state.
    pub sched_state: ThreadSchedState,
    /// Core the thread is currently assigned to.
    pub active_core: usize,
    /// `true` when the thread is scheduled onto `active_core`; `false` while
    /// detached onto suggested queues by `svcSleepThread(-2)` (`YieldToAnyThread`).
    pub active_core_valid: bool,
    /// Preferred (ideal) virtual core (`-1` = `IdealCoreDontCare`, `0..4` = core index).
    pub preferred_core: i32,
    /// Affinity mask of cores the thread may run on.
    pub affinity_mask: u64,
    /// Monotonic scheduler tick captured when this thread was last descheduled
    /// from a core (C# `KThread.LastScheduledTime`), used by load-balancing yields.
    pub last_scheduled_time: u64,
    /// Guest entry point.
    pub entrypoint: u64,
    /// Argument passed to the entry point.
    pub argument: u64,
    /// Top of the thread's stack.
    pub stack_top: u64,
    /// Guest CPU register context (set up at creation, run by the JIT in Phase 6).
    pub context: KThreadContext,
    /// `true` once the thread has terminated.
    pub terminated: bool,
    /// Armed by `svcCancelSynchronization` while the thread is not waiting: its
    /// next cancellable wait returns `Cancelled` immediately (C#
    /// `KThread.SyncCancelled`).
    pub sync_cancelled: bool,
    /// `true` while suspended by `svcSetThreadActivity(handle, paused=true)`.
    pub activity_paused: bool,
    /// Monotonic wait generation incremented on every block/wake transition so a
    /// stale `KTimeManager` fire from a prior timed wait can never time out a
    /// subsequent wait on the same thread.
    pub wait_generation: u64,
    /// `true` only when the thread's current blocked wait has a finite positive
    /// timeout (`timeout > 0`). Infinite waits (`timeout < 0`) keep this `false`.
    pub wait_has_timeout: bool,
    /// `true` while the thread is preemption-pinned to `pinned_core` (Horizon
    /// TLS `UserDisableCount != 0` interrupt/syscall pin until `SVC 0x36`).
    pub is_pinned: bool,
    /// Virtual core index (`0..4`) on which this thread is currently pinned.
    pub pinned_core: Option<usize>,
    /// Original `base_priority` saved before pinning (restored on unpin).
    pub pinned_saved_base_priority: usize,
    /// Original `preferred_core` saved before pinning (restored on unpin).
    pub pinned_saved_preferred_core: i32,
    /// Original `affinity_mask` saved before pinning (restored on unpin).
    pub pinned_saved_affinity_mask: u64,
    /// The wait the thread is currently blocked in.
    pub(crate) wait_kind: WaitKind,
    /// Host-side mailbox its waker publishes the wait result to, if attached.
    pub(crate) wait_result_slot: Option<Arc<WaitResultSlot>>,
}

impl KThread {
    /// Creates a thread with the given id, owner, entry point and priority,
    /// initially paused (not yet runnable).
    #[must_use]
    #[allow(clippy::too_many_arguments)] // mirrors C# KThread.Initialize's parameter set
    pub fn new(
        id: ThreadId,
        owner_process_id: u64,
        name: impl Into<String>,
        entrypoint: u64,
        argument: u64,
        stack_top: u64,
        priority: usize,
        preferred_core: usize,
    ) -> Self {
        let pref_i32 = i32::try_from(preferred_core).unwrap_or(0);
        Self {
            id,
            owner_process_id,
            name: name.into(),
            priority,
            base_priority: priority,
            sched_state: ThreadSchedState::PAUSED,
            active_core: preferred_core,
            active_core_valid: true,
            preferred_core: pref_i32,
            affinity_mask: 1u64 << preferred_core,
            last_scheduled_time: 0,
            entrypoint,
            argument,
            stack_top,
            context: KThreadContext::new(entrypoint, argument, stack_top),
            terminated: false,
            sync_cancelled: false,
            activity_paused: false,
            wait_generation: 0,
            wait_has_timeout: false,
            is_pinned: false,
            pinned_core: None,
            pinned_saved_base_priority: priority,
            pinned_saved_preferred_core: pref_i32,
            pinned_saved_affinity_mask: 1u64 << preferred_core,
            wait_kind: WaitKind::Plain,
            wait_result_slot: None,
        }
    }

    /// `true` if the thread is currently runnable.
    #[must_use]
    pub const fn is_runnable(&self) -> bool {
        self.sched_state.is_runnable()
    }
}
