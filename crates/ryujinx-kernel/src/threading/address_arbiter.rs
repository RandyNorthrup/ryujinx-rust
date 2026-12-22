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

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

use super::ThreadId;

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

#[derive(Debug, Clone, Copy)]
struct Waiter {
    address: u64,
    thread: ThreadId,
    priority: usize,
}

/// Tracks threads blocked on guest addresses (both arbiter and condition-variable
/// waits), waking them in priority order.
#[derive(Debug, Clone, Default)]
pub struct KAddressArbiter {
    arbiter_waiters: Vec<Waiter>,
    condvar_waiters: Vec<Waiter>,
}

/// Wakes up to `count` highest-priority waiters on `address` from `queue`
/// (`count <= 0` wakes all, matching Horizon OS / C# `KAddressArbiter`),
/// removing and returning them in wake order.
fn wake(queue: &mut Vec<Waiter>, address: u64, count: i32) -> Vec<ThreadId> {
    let mut matching: Vec<usize> = (0..queue.len())
        .filter(|&i| queue[i].address == address)
        .collect();
    // Stable sort by priority keeps FIFO order within a priority.
    matching.sort_by_key(|&i| queue[i].priority);

    let take = if count <= 0 {
        matching.len()
    } else {
        usize::try_from(count).unwrap_or(0).min(matching.len())
    };

    let wake_indices: Vec<usize> = matching[..take].to_vec();
    let woken: Vec<ThreadId> = wake_indices.iter().map(|&i| queue[i].thread).collect();

    let mut index = 0;
    queue.retain(|_| {
        let keep = !wake_indices.contains(&index);
        index += 1;
        keep
    });
    woken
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
        self.arbiter_waiters.push(Waiter {
            address,
            thread,
            priority,
        });
        Ok(decrement)
    }

    /// Register `thread` as an arbiter waiter on `address` after the SVC handler
    /// has verified the comparison condition (and applied any conditional
    /// decrement) against guest memory.
    pub fn register_arbiter_waiter(&mut self, address: u64, thread: ThreadId, priority: usize) {
        self.arbiter_waiters.push(Waiter {
            address,
            thread,
            priority,
        });
    }

    /// Remove `thread` from the arbiter waiter list (whatever address it waits
    /// on), returning whether it was present. Used when a `svcWaitForAddress`
    /// times out before a `svcSignalToAddress` wakes it.
    pub fn remove_arbiter_waiter(&mut self, thread: ThreadId) -> bool {
        let before = self.arbiter_waiters.len();
        self.arbiter_waiters.retain(|w| w.thread != thread);
        self.arbiter_waiters.len() != before
    }

    /// Wakes up to `count` waiters on an arbiter `address` (`count <= 0` = all).
    pub fn signal(&mut self, address: u64, count: i32) -> Vec<ThreadId> {
        wake(&mut self.arbiter_waiters, address, count)
    }

    /// Number of threads waiting on an arbiter `address`.
    #[must_use]
    pub fn arbiter_waiter_count(&self, address: u64) -> usize {
        self.arbiter_waiters
            .iter()
            .filter(|w| w.address == address)
            .count()
    }

    /// The arbiter address `thread` is waiting on, if any (diagnostics).
    #[must_use]
    pub fn arbiter_wait_address(&self, thread: ThreadId) -> Option<u64> {
        self.arbiter_waiters
            .iter()
            .find(|w| w.thread == thread)
            .map(|w| w.address)
    }

    /// The condition-variable address `thread` is waiting on, if any (diagnostics).
    #[must_use]
    pub fn condvar_wait_address(&self, thread: ThreadId) -> Option<u64> {
        self.condvar_waiters
            .iter()
            .find(|w| w.thread == thread)
            .map(|w| w.address)
    }

    /// Blocks `thread` on a condition-variable `address`
    /// (`svcWaitProcessWideKeyAtomic`).
    pub fn wait_condvar(&mut self, address: u64, thread: ThreadId, priority: usize) {
        self.condvar_waiters.push(Waiter {
            address,
            thread,
            priority,
        });
    }

    /// Wakes up to `count` waiters on a condition-variable `address`
    /// (`svcSignalProcessWideKey`; `count <= 0` = all).
    pub fn signal_condvar(&mut self, address: u64, count: i32) -> Vec<ThreadId> {
        wake(&mut self.condvar_waiters, address, count)
    }

    /// Number of threads waiting on a condition-variable `address`.
    #[must_use]
    pub fn condvar_waiter_count(&self, address: u64) -> usize {
        self.condvar_waiters
            .iter()
            .filter(|w| w.address == address)
            .count()
    }

    /// Remove `thread` from the condition-variable waiter list (whatever address
    /// it waits on), returning whether it was present. Used when a wait times out
    /// before a `signal_condvar` wakes it, so a later signal does not double-wake
    /// it.
    pub fn remove_condvar_waiter(&mut self, thread: ThreadId) -> bool {
        let before = self.condvar_waiters.len();
        self.condvar_waiters.retain(|w| w.thread != thread);
        self.condvar_waiters.len() != before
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
}
