// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Threads and scheduling (M5.4). Corresponds to C#
//! `Ryujinx.HLE.HOS.Kernel.Threading`.

pub mod address_arbiter;
pub mod critical_section;
pub mod event;
pub(crate) mod fast_collections;
pub mod priority_queue;
pub mod scheduler;
pub mod sync_shards;
pub mod synchronization;
pub mod thread;
pub mod thread_context;
pub mod thread_sched_state;
pub mod time_manager;
pub mod wait_result;

pub use address_arbiter::{ArbitrationType, KAddressArbiter};
pub use critical_section::KCriticalSection;
pub use event::{KEvent, KReadableEvent};
pub use priority_queue::{KPriorityQueue, PRIORITIES_COUNT, ThreadId};
pub use scheduler::KScheduler;
pub use sync_shards::{CondVarWaitOutcome, CondVarWaitRequest, KernelSyncHooks, SyncTable};
pub use synchronization::{WaitResult, wait_synchronization};
pub use thread::{KThread, LOWEST_PRIORITY};
pub use thread_context::KThreadContext;
pub use thread_sched_state::ThreadSchedState;
pub use time_manager::KTimeManager;
pub use wait_result::WaitResultSlot;
