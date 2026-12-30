// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU syncpoints -- the host fence counters behind `/dev/nvhost-ctrl`.
//!
//! A syncpoint is a monotonically-incrementing 32-bit counter the GPU bumps as
//! it completes work. The guest waits for a syncpoint to reach a *threshold*
//! (`SyncptWait`); because the counters wrap, "reached" is a modular comparison
//! (the value is at or past the threshold within half the 32-bit range).
//!
//! Mirrors the host syncpoint manager in C#
//! `Ryujinx.HLE.HOS.Services.Nv.NvDrvServices.NvHostCtrl` /
//! `Ryujinx.Graphics.Gpu.Synchronization`.

use std::sync::Arc;

/// Called with `(id, value)` right after that syncpoint's counter advanced,
/// before the waiters it releases are woken.
pub type IncrementObserver = Arc<dyn Fn(usize, u32) + Send + Sync>;

/// The number of hardware syncpoints exposed by the GPU.
pub const MAX_SYNCPOINTS: usize = 192;

/// An opaque ticket for a registered threshold callback, used to cancel it.
///
/// Mirrors C# `Ryujinx.Graphics.Gpu.Synchronization.SyncpointWaiterHandle`:
/// C# identifies a waiter by object reference; here a small copyable id from a
/// monotonic counter plays that role across the `nvdrv` <-> GPU seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WaiterHandle(u64);

impl WaiterHandle {
    /// Wrap a backend-issued raw waiter id (each backend mints unique ids from
    /// its own monotonic counter).
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// The raw waiter id this handle wraps.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// The GPU syncpoint operations `nvdrv` needs, as a **dependency-inversion seam**.
///
/// `nvdrv` lives in `ryujinx-horizon`, below the graphics stack, so it cannot name
/// `ryujinx-graphics-gpu`'s real `SynchronizationManager` directly. Instead it
/// holds an `Arc<dyn GpuSyncpoints>`: the live executor (`ryujinx-hle`) backs it
/// with the real GPU's syncpoints -- the counters the host-side GPU advances as it
/// completes work -- while the in-crate default ([`LocalSyncpoints`]) and the unit
/// tests use a self-contained set. Methods take `&self` (interior mutability) so
/// the guest's `nvdrv` view and the host GPU can share a single set. Mirrors how
/// C# `nvdrv` reads/waits through `Ryujinx.Graphics.Gpu.Synchronization`.
pub trait GpuSyncpoints: Send + Sync + std::fmt::Debug {
    /// Read syncpoint `id`'s current value, or `None` for an out-of-range id.
    fn read(&self, id: usize) -> Option<u32>;

    /// Increment syncpoint `id` by one (the GPU completing a unit of work),
    /// returning the new value, or `None` for an out-of-range id.
    fn increment(&self, id: usize) -> Option<u32>;

    /// Evaluate a wait for syncpoint `id` to reach `threshold` (wrap-aware). An
    /// out-of-range id is treated as already signalled.
    fn wait(&self, id: usize, threshold: u32) -> WaitResult;

    /// Register `callback` to run exactly once when syncpoint `id` reaches
    /// `threshold`, mirroring C# `Syncpoint.RegisterCallback`
    /// (`Ryujinx.Graphics.Gpu/Synchronization/Syncpoint.cs:37-60`).
    ///
    /// The already-signalled check is C#'s **plain unsigned** `Value >=
    /// threshold` comparison (not the wrap-aware modular comparison the HLE
    /// expiry checks use), evaluated under the same lock [`Self::increment`]
    /// drains waiters under, so no increment can slip between the check and the
    /// registration. If the threshold is already reached -- or `id` is out of
    /// range (an invalid syncpoint never blocks; C# throws instead) -- the
    /// callback is invoked inline and `None` is returned, matching C# returning
    /// `null` with the callback already called. Otherwise the waiter is queued
    /// and a [`WaiterHandle`] for [`Self::unregister_callback`] is returned.
    fn register_callback(
        &self,
        id: usize,
        threshold: u32,
        callback: Box<dyn FnOnce() + Send>,
    ) -> Option<WaiterHandle>;

    /// Remove a pending waiter so its callback never fires (event
    /// cancellation), mirroring C# `Syncpoint.UnregisterCallback`
    /// (`Syncpoint.cs:62-68`). A handle whose callback already fired (or was
    /// already unregistered) is a no-op, like C# `List.Remove` of an absent
    /// item; an increment that already claimed the waiter wins the race, as in
    /// C#.
    fn unregister_callback(&self, id: usize, handle: WaiterHandle);

    /// Install the observer of counter increments, letting a guest-visible copy
    /// of the counters (the Switch 2 `GSV` shared memory) follow them live
    /// instead of at its next periodic refresh. It is first called for every
    /// counter, then runs on whichever thread increments one, so it must be
    /// brief and may read syncpoints but not increment them. A later observer
    /// replaces it. The default keeps none.
    fn set_increment_observer(&self, _observer: IncrementObserver) {}
}

/// The in-crate [`GpuSyncpoints`]: an interior-mutable [`Syncpoints`] set plus
/// per-syncpoint threshold waiters.
///
/// Folds the counters of C# `SynchronizationManager` and the waiter lists of
/// C# `Syncpoint` under one lock. The default backing when no host GPU is
/// injected (tests + the headless boot).
pub struct LocalSyncpoints(parking_lot::Mutex<LocalSyncpointsState>);

/// The lock-guarded interior of [`LocalSyncpoints`]: counters and waiters
/// share one mutex so the registration-time signalled check and the
/// increment-time waiter drain are mutually exclusive (the C# `Syncpoint`
/// takes `lock (_waiters)` around both, `Syncpoint.cs:39` and `:81`).
struct LocalSyncpointsState {
    counters: Syncpoints,
    waiters: [Vec<Waiter>; MAX_SYNCPOINTS],
    next_handle: u64,
}

/// One registered threshold callback, the C# `SyncpointWaiterHandle` entry of
/// a `Syncpoint`'s `_waiters` list.
struct Waiter {
    handle: WaiterHandle,
    threshold: u32,
    callback: Box<dyn FnOnce() + Send>,
}

impl LocalSyncpointsState {
    /// Remove and return every waiter whose threshold `value` has reached,
    /// preserving registration order (C# `Syncpoint.Increment` drains with an
    /// in-order `RemoveAll` scan, `Syncpoint.cs:81-103`). The comparison is
    /// C#'s plain unsigned `currentValue >= item.Threshold`.
    fn drain_due_waiters(&mut self, id: usize, value: u32) -> Vec<Waiter> {
        let Some(list) = self.waiters.get_mut(id) else {
            return Vec::new();
        };
        let mut due = Vec::new();
        let mut i = 0;
        while i < list.len() {
            if value >= list[i].threshold {
                due.push(list.remove(i));
            } else {
                i += 1;
            }
        }
        due
    }
}

impl std::fmt::Debug for LocalSyncpoints {
    // The waiter callbacks are opaque `FnOnce` boxes; an opaque label is all
    // the `Debug` bound on `GpuSyncpoints` needs.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalSyncpoints").finish_non_exhaustive()
    }
}

impl LocalSyncpoints {
    /// Create a fresh local syncpoint set, all counters at zero, no waiters.
    #[must_use]
    pub const fn new() -> Self {
        Self(parking_lot::Mutex::new(LocalSyncpointsState {
            counters: Syncpoints::new(),
            waiters: [const { Vec::new() }; MAX_SYNCPOINTS],
            next_handle: 0,
        }))
    }
}

impl Default for LocalSyncpoints {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuSyncpoints for LocalSyncpoints {
    fn read(&self, id: usize) -> Option<u32> {
        self.0.lock().counters.read(id)
    }

    fn increment(&self, id: usize) -> Option<u32> {
        let mut state = self.0.lock();
        let value = state.counters.increment(id)?;
        let due = state.drain_due_waiters(id, value);
        drop(state);
        // Fire the callbacks after releasing the lock: a callback may block or
        // re-enter and register another waiter, which would deadlock under the
        // (non-reentrant) mutex. C# does the same for the same reason
        // (`Syncpoint.cs:105-120`).
        for waiter in due {
            (waiter.callback)();
        }
        Some(value)
    }

    fn wait(&self, id: usize, threshold: u32) -> WaitResult {
        self.0.lock().counters.wait(id, threshold)
    }

    fn register_callback(
        &self,
        id: usize,
        threshold: u32,
        callback: Box<dyn FnOnce() + Send>,
    ) -> Option<WaiterHandle> {
        let mut state = self.0.lock();
        match state.counters.read(id) {
            // Not yet signalled: queue the waiter under the same lock the
            // signalled check ran under, so no concurrent increment can slip
            // between check and registration (C# `Syncpoint.cs:37-60`).
            Some(value) if value < threshold => {
                let handle = WaiterHandle::from_raw(state.next_handle);
                state.next_handle += 1;
                state.waiters[id].push(Waiter {
                    handle,
                    threshold,
                    callback,
                });
                Some(handle)
            }
            // Already signalled (or an out-of-range id, which never blocks):
            // the waiter is never queued, so no increment can also fire it --
            // invoking the callback after releasing the lock is therefore
            // race-free. C# invokes it inside the lock (`Syncpoint.cs:43`),
            // which its re-entrant `Monitor` tolerates; a parking_lot mutex
            // does not, so the invocation moves outside.
            _ => {
                drop(state);
                callback();
                None
            }
        }
    }

    fn unregister_callback(&self, id: usize, handle: WaiterHandle) {
        let mut state = self.0.lock();
        if let Some(list) = state.waiters.get_mut(id) {
            list.retain(|waiter| waiter.handle != handle);
        }
    }
}

/// Whether a wait on a syncpoint threshold is already satisfied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitResult {
    /// The threshold has been reached; the wait completes immediately.
    Signalled,
    /// The threshold has not been reached yet.
    Pending,
}

/// The set of GPU syncpoint counters.
#[derive(Debug)]
pub struct Syncpoints {
    counters: [u32; MAX_SYNCPOINTS],
}

impl Default for Syncpoints {
    fn default() -> Self {
        Self::new()
    }
}

impl Syncpoints {
    /// Create the syncpoint set, all counters at zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counters: [0; MAX_SYNCPOINTS],
        }
    }

    /// Read syncpoint `id`'s current value.
    #[must_use]
    pub fn read(&self, id: usize) -> Option<u32> {
        self.counters.get(id).copied()
    }

    /// Increment syncpoint `id` by one (the GPU completing one unit of work),
    /// returning the new value.
    pub fn increment(&mut self, id: usize) -> Option<u32> {
        self.increment_by(id, 1)
    }

    /// Increment syncpoint `id` by `amount` (wrapping), returning the new value.
    pub fn increment_by(&mut self, id: usize, amount: u32) -> Option<u32> {
        let slot = self.counters.get_mut(id)?;
        *slot = slot.wrapping_add(amount);
        Some(*slot)
    }

    /// Whether syncpoint `id` has reached `threshold`, using the wrap-aware
    /// modular comparison (the value is within `[threshold, threshold + 2^31)`).
    /// Returns `false` for an out-of-range id.
    #[must_use]
    pub fn is_reached(&self, id: usize, threshold: u32) -> bool {
        self.read(id)
            .is_some_and(|value| value.wrapping_sub(threshold) < 0x8000_0000)
    }

    /// Evaluate a wait for syncpoint `id` to reach `threshold`. An out-of-range
    /// id is treated as already signalled (matches the guest expectation that an
    /// invalid syncpoint never blocks).
    #[must_use]
    pub fn wait(&self, id: usize, threshold: u32) -> WaitResult {
        if id >= MAX_SYNCPOINTS || self.is_reached(id, threshold) {
            WaitResult::Signalled
        } else {
            WaitResult::Pending
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuSyncpoints, LocalSyncpoints, MAX_SYNCPOINTS, Syncpoints, WaitResult};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn increment_and_read() {
        let mut sp = Syncpoints::new();
        assert_eq!(sp.read(0), Some(0));
        assert_eq!(sp.increment(0), Some(1));
        assert_eq!(sp.increment_by(0, 5), Some(6));
        assert_eq!(sp.read(0), Some(6));
        assert_eq!(sp.read(MAX_SYNCPOINTS), None);
    }

    #[test]
    fn wait_resolves_when_threshold_reached() {
        let mut sp = Syncpoints::new();
        assert_eq!(sp.wait(0, 3), WaitResult::Pending);
        sp.increment_by(0, 2);
        assert_eq!(sp.wait(0, 3), WaitResult::Pending);
        sp.increment(0); // value = 3
        assert_eq!(sp.wait(0, 3), WaitResult::Signalled);
        assert_eq!(
            sp.wait(0, 2),
            WaitResult::Signalled,
            "past threshold also signalled"
        );
    }

    #[test]
    fn comparison_is_wrap_aware() {
        let mut sp = Syncpoints::new();
        // Drive the counter just past the wrap point.
        sp.increment_by(5, u32::MAX); // value = 0xFFFF_FFFF
        assert!(sp.is_reached(5, 0xFFFF_FFF0));
        assert!(!sp.is_reached(5, 0)); // 0 is "ahead" of 0xFFFF_FFFF

        sp.increment_by(5, 2); // wraps to 1
        assert!(
            sp.is_reached(5, 1),
            "wrapped value reaches a small threshold"
        );
        assert!(
            sp.is_reached(5, 0xFFFF_FFFF),
            "still at/just past the pre-wrap value"
        );
    }

    #[test]
    fn invalid_syncpoint_never_blocks() {
        let sp = Syncpoints::new();
        assert_eq!(sp.wait(MAX_SYNCPOINTS, 100), WaitResult::Signalled);
    }

    /// A counting callback: bumps `counter` when fired.
    fn counting_callback(counter: &Arc<AtomicU32>) -> Box<dyn FnOnce() + Send> {
        let counter = Arc::clone(counter);
        Box::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
        })
    }

    #[test]
    fn register_then_increment_fires_exactly_once() {
        let sp = LocalSyncpoints::new();
        let fired = Arc::new(AtomicU32::new(0));

        let handle = sp.register_callback(3, 2, counting_callback(&fired));
        assert!(handle.is_some(), "below threshold: waiter queued");
        assert_eq!(fired.load(Ordering::SeqCst), 0);

        sp.increment(3);
        assert_eq!(fired.load(Ordering::SeqCst), 0, "value 1 < threshold 2");
        sp.increment(3);
        assert_eq!(fired.load(Ordering::SeqCst), 1, "threshold reached");
        sp.increment(3);
        sp.increment(3);
        assert_eq!(
            fired.load(Ordering::SeqCst),
            1,
            "auto-unregistered after firing"
        );
    }

    #[test]
    fn register_past_threshold_fires_inline_and_returns_none() {
        let sp = LocalSyncpoints::new();
        sp.increment(0);
        sp.increment(0); // value = 2

        let fired = Arc::new(AtomicU32::new(0));
        let handle = sp.register_callback(0, 2, counting_callback(&fired));
        assert!(handle.is_none(), "C# returns null when Value >= threshold");
        assert_eq!(fired.load(Ordering::SeqCst), 1, "callback invoked inline");

        // Later increments must not fire it again (it was never queued).
        sp.increment(0);
        assert_eq!(fired.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn register_on_invalid_syncpoint_fires_inline() {
        // An invalid syncpoint never blocks (crate convention; C# throws).
        let sp = LocalSyncpoints::new();
        let fired = Arc::new(AtomicU32::new(0));
        let handle = sp.register_callback(MAX_SYNCPOINTS, 1, counting_callback(&fired));
        assert!(handle.is_none());
        assert_eq!(fired.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn unregister_prevents_firing() {
        let sp = LocalSyncpoints::new();
        let fired = Arc::new(AtomicU32::new(0));

        let handle = sp
            .register_callback(1, 1, counting_callback(&fired))
            .expect("below threshold");
        sp.unregister_callback(1, handle);

        sp.increment(1);
        sp.increment(1);
        assert_eq!(
            fired.load(Ordering::SeqCst),
            0,
            "cancelled waiter never fires"
        );

        // Unregistering again (or on the wrong id) is a harmless no-op.
        sp.unregister_callback(1, handle);
        sp.unregister_callback(MAX_SYNCPOINTS, handle);
    }

    #[test]
    fn unregister_leaves_other_waiters_intact() {
        let sp = LocalSyncpoints::new();
        let kept = Arc::new(AtomicU32::new(0));
        let cancelled = Arc::new(AtomicU32::new(0));

        let cancel_me = sp
            .register_callback(2, 1, counting_callback(&cancelled))
            .expect("queued");
        sp.register_callback(2, 1, counting_callback(&kept))
            .expect("queued");
        sp.unregister_callback(2, cancel_me);

        sp.increment(2);
        assert_eq!(cancelled.load(Ordering::SeqCst), 0);
        assert_eq!(kept.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn increment_register_race_loses_no_callback() {
        // One thread increments syncpoint 0 up to N while another registers a
        // waiter for every threshold 1..=N. Every callback must fire exactly
        // once, either inline (register saw the value already past) or from an
        // increment's drain -- the shared lock makes losing one impossible.
        const N: u32 = 1000;
        let sp = Arc::new(LocalSyncpoints::new());
        let fired = Arc::new(AtomicU32::new(0));

        let incrementer = {
            let sp = Arc::clone(&sp);
            std::thread::spawn(move || {
                for _ in 0..N {
                    sp.increment(0);
                }
            })
        };
        for threshold in 1..=N {
            sp.register_callback(0, threshold, counting_callback(&fired));
        }
        incrementer.join().expect("incrementer");

        assert_eq!(sp.read(0), Some(N));
        assert_eq!(
            fired.load(Ordering::SeqCst),
            N,
            "every threshold <= N fired once"
        );
    }

    #[test]
    fn near_wrap_threshold_matches_csharp_unsigned_compare() {
        // C# `Syncpoint` compares with plain unsigned `Value >= threshold`
        // (`Syncpoint.cs:41` and `:85`), NOT the wrap-aware modular comparison
        // the HLE-side expiry checks use. So at value 0xFFFF_FFFE a waiter for
        // threshold 2 is treated as already signalled (fires inline), while a
        // waiter for 0xFFFF_FFFF queues and fires on the next increment.
        let sp = LocalSyncpoints::new();
        {
            // Reach 0xFFFF_FFFE via the bulk helper under the shared lock
            // (incrementing 4 billion times through the trait would be slow).
            let mut state = sp.0.lock();
            state.counters.increment_by(9, 0xFFFF_FFFE);
        }

        let inline = Arc::new(AtomicU32::new(0));
        assert!(
            sp.register_callback(9, 2, counting_callback(&inline))
                .is_none(),
            "0xFFFF_FFFE >= 2 unsigned: already signalled, exactly as in C#"
        );
        assert_eq!(inline.load(Ordering::SeqCst), 1);

        let at_max = Arc::new(AtomicU32::new(0));
        let handle = sp.register_callback(9, u32::MAX, counting_callback(&at_max));
        assert!(handle.is_some(), "0xFFFF_FFFE < 0xFFFF_FFFF: queued");
        sp.increment(9); // value = 0xFFFF_FFFF
        assert_eq!(at_max.load(Ordering::SeqCst), 1);

        // After the counter wraps to 0, a small threshold queues again and
        // fires once the counter climbs back to it.
        sp.increment(9); // wraps to 0
        let post_wrap = Arc::new(AtomicU32::new(0));
        let handle = sp.register_callback(9, 2, counting_callback(&post_wrap));
        assert!(handle.is_some(), "0 < 2: queued");
        sp.increment(9);
        assert_eq!(post_wrap.load(Ordering::SeqCst), 0);
        sp.increment(9);
        assert_eq!(post_wrap.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn callback_may_reregister_without_deadlocking() {
        // A firing callback re-enters the syncpoint set and registers another
        // waiter -- legal because callbacks run outside the lock (C#
        // `Syncpoint.cs:105-120`).
        let sp = Arc::new(LocalSyncpoints::new());
        let second_fired = Arc::new(AtomicU32::new(0));

        let chained = {
            let sp = Arc::clone(&sp);
            let second_fired = Arc::clone(&second_fired);
            Box::new(move || {
                sp.register_callback(4, 2, counting_callback(&second_fired));
            })
        };
        sp.register_callback(4, 1, chained).expect("queued");

        sp.increment(4); // fires the first, which registers the second
        assert_eq!(second_fired.load(Ordering::SeqCst), 0);
        sp.increment(4); // fires the chained waiter
        assert_eq!(second_fired.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn inline_fire_may_reregister_without_deadlocking() {
        // The already-signalled inline invocation also runs outside the lock,
        // so it too may re-enter and register (C# relies on `Monitor`
        // re-entrancy for this; see `register_callback`'s divergence note).
        let sp = Arc::new(LocalSyncpoints::new());
        sp.increment(6); // value = 1

        let second_fired = Arc::new(AtomicU32::new(0));
        let chained = {
            let sp = Arc::clone(&sp);
            let second_fired = Arc::clone(&second_fired);
            Box::new(move || {
                sp.register_callback(6, 2, counting_callback(&second_fired));
            })
        };
        assert!(
            sp.register_callback(6, 1, chained).is_none(),
            "fires inline"
        );
        sp.increment(6);
        assert_eq!(second_fired.load(Ordering::SeqCst), 1);
    }
}
