// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The GPU-backed [`GpuSyncpoints`] -- the host-side seam between `nvdrv` and the
//! real `ryujinx-graphics-gpu` syncpoint subsystem.
//!
//! `nvdrv` (in `ryujinx-horizon`) reads, waits on, and increments syncpoints
//! through the [`GpuSyncpoints`] trait, defaulting to a private in-crate set. The
//! live executor injects this adapter instead, backing those operations with the
//! GPU's real [`SynchronizationManager`] -- the same counters the host-side GPU
//! advances as it completes submitted work. This is the dependency-inversion that
//! lets the OS-services layer drive the graphics stack without depending on it.
//!
//! Mirrors C#, where `nvdrv` and `Ryujinx.Graphics.Gpu.Synchronization` live in
//! the same `Ryujinx.HLE` assembly and share one syncpoint set.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ryujinx_graphics_gpu::synchronization::{
    MAX_HARDWARE_SYNCPOINTS, SynchronizationManager, SyncpointWaiterHandle,
};
use ryujinx_horizon::services::syncpoints::{
    GpuSyncpoints, IncrementObserver, WaitResult, WaiterHandle,
};

/// A registered callback awaiting its threshold: taken (at most once) by
/// whichever of "the syncpoint fired" and "the caller unregistered" wins.
type CallbackCell = parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>;

/// The adapter's live waiters, keyed by the raw [`WaiterHandle`] id, storing
/// the manager's monotonic waiter token (once registered) alongside its cell.
type PendingWaiters = parking_lot::Mutex<HashMap<u64, (Option<u64>, Arc<CallbackCell>)>>;

/// A [`GpuSyncpoints`] backed by the GPU's real [`SynchronizationManager`].
pub struct GpuBackedSyncpoints {
    manager: Arc<SynchronizationManager>,
    /// Callback cells for waiters registered through [`GpuSyncpoints::register_callback`],
    /// so [`GpuSyncpoints::unregister_callback`] can neutralize them (see the
    /// divergence note there). Shared with the adapted manager callbacks,
    /// which remove their own entry when they fire.
    pending: Arc<PendingWaiters>,
    /// Monotonic source of raw [`WaiterHandle`] ids.
    next_handle: AtomicU64,
}

impl std::fmt::Debug for GpuBackedSyncpoints {
    // `SynchronizationManager` holds waiter callbacks and is not `Debug`; the seam
    // only needs an opaque label (the `GpuSyncpoints` trait requires `Debug`).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBackedSyncpoints")
            .finish_non_exhaustive()
    }
}

impl GpuBackedSyncpoints {
    /// Adapt a shared [`SynchronizationManager`] into the `nvdrv` syncpoint seam.
    #[must_use]
    pub fn new(manager: Arc<SynchronizationManager>) -> Self {
        Self {
            manager,
            pending: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            next_handle: AtomicU64::new(0),
        }
    }

    /// The wrapped manager (so the host-side GPU can advance the same set).
    #[must_use]
    pub const fn manager(&self) -> &Arc<SynchronizationManager> {
        &self.manager
    }
}

/// Take a cell's callback (if neither fired nor unregistered yet) and invoke
/// it with no lock held -- the take decides exactly-once, the invocation stays
/// outside every lock so a callback may re-enter and register another waiter.
fn take_and_invoke(cell: &CallbackCell) {
    let callback = cell.lock().take();
    if let Some(callback) = callback {
        callback();
    }
}

impl GpuSyncpoints for GpuBackedSyncpoints {
    fn read(&self, id: usize) -> Option<u32> {
        (id < MAX_HARDWARE_SYNCPOINTS).then(|| self.manager.get_syncpoint_value(syncpoint_id(id)))
    }

    fn increment(&self, id: usize) -> Option<u32> {
        (id < MAX_HARDWARE_SYNCPOINTS).then(|| self.manager.increment_syncpoint(syncpoint_id(id)))
    }

    fn set_increment_observer(&self, observer: IncrementObserver) {
        // On the manager, so it also sees the increments the GPU makes there
        // without going through this adapter.
        self.manager
            .set_shm_observer(Some(Arc::new(move |id, value| {
                observer(id as usize, value);
            })));
    }

    fn wait(&self, id: usize, threshold: u32) -> WaitResult {
        // A non-blocking, wrap-aware check (the GPU advances the counter as it
        // completes work; the caller -- `nvdrv`'s `SyncptWait` -- decides whether a
        // pending wait times out). An out-of-range id never blocks, matching the
        // guest's expectation that an invalid syncpoint is already signalled.
        if id >= MAX_HARDWARE_SYNCPOINTS {
            return WaitResult::Signalled;
        }
        let value = self.manager.get_syncpoint_value(syncpoint_id(id));
        if value.wrapping_sub(threshold) < 0x8000_0000 {
            WaitResult::Signalled
        } else {
            WaitResult::Pending
        }
    }

    fn register_callback(
        &self,
        id: usize,
        threshold: u32,
        callback: Box<dyn FnOnce() + Send>,
    ) -> Option<WaiterHandle> {
        // Delegates to `SynchronizationManager::register_callback_on_syncpoint`
        // (C# `SynchronizationManager.RegisterCallbackOnSyncpoint`). An
        // out-of-range id never blocks (crate convention; C# throws).
        if id >= MAX_HARDWARE_SYNCPOINTS {
            callback();
            return None;
        }

        // Lock-free, allocation-free fast path when the counter has already
        // reached `threshold` (mirrors `Syncpoint::is_reached`).
        let sid = syncpoint_id(id);
        let value = self.manager.get_syncpoint_value(sid);
        if value.wrapping_sub(threshold) < 0x8000_0000 {
            callback();
            return None;
        }

        let raw = self.next_handle.fetch_add(1, Ordering::Relaxed);
        let cell: Arc<CallbackCell> = Arc::new(parking_lot::Mutex::new(Some(callback)));
        // Publish the cell before registering, so a waiter that fires between
        // the manager queuing it and this function returning finds (and
        // removes) its entry instead of leaving a stale one behind.
        self.pending.lock().insert(raw, (None, Arc::clone(&cell)));

        let adapted = {
            let pending = Arc::clone(&self.pending);
            let cell = Arc::clone(&cell);
            Arc::new(move |waiter: Option<&SyncpointWaiterHandle>| {
                // `None` is the manager's already-past-threshold call, made
                // while it still holds its per-syncpoint waiter lock
                // (graphics `syncpoint.rs` `register_callback`); defer to the
                // registration path below, which invokes the callback after
                // that lock is released, so an inline fire that re-enters and
                // registers another waiter cannot deadlock. `Some` is a real
                // threshold fire from `Syncpoint::increment`, dispatched
                // outside the lock exactly like C# `Syncpoint.cs:105-120`.
                if waiter.is_some() {
                    pending.lock().remove(&raw);
                    take_and_invoke(&cell);
                }
            })
        };

        self.manager
            .register_callback_on_syncpoint(sid, threshold, adapted)
            .map_or_else(
                || {
                    // Already past threshold: the manager called `adapted(None)` and
                    // queued nothing, so no increment can race this inline invocation
                    // (C# invokes the callback under its re-entrant lock instead,
                    // `Syncpoint.cs:41-45`).
                    self.pending.lock().remove(&raw);
                    take_and_invoke(&cell);
                    None
                },
                |token| {
                    if let Some(entry) = self.pending.lock().get_mut(&raw) {
                        entry.0 = Some(token);
                    }
                    Some(WaiterHandle::from_raw(raw))
                },
            )
    }

    fn unregister_callback(&self, id: usize, handle: WaiterHandle) {
        if id >= MAX_HARDWARE_SYNCPOINTS {
            return;
        }
        let removed = self.pending.lock().remove(&handle.raw());
        if let Some((token, cell)) = removed {
            // Empty the callback cell first so even a concurrent increment that
            // already popped this waiter cannot invoke it, then remove the
            // manager-side entry by its never-reused token so cancelled waiters
            // never accumulate in `Syncpoint::waiters`.
            cell.lock().take();
            if let Some(token) = token {
                self.manager.unregister_callback(syncpoint_id(id), token);
            }
        }
    }
}

/// Narrow a bounds-checked syncpoint index (`< MAX_HARDWARE_SYNCPOINTS`, i.e. well
/// within `u32`) to the manager's `u32` id without an `as` cast.
fn syncpoint_id(id: usize) -> u32 {
    u32::try_from(id).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::{GpuBackedSyncpoints, MAX_HARDWARE_SYNCPOINTS};
    use ryujinx_graphics_gpu::synchronization::SynchronizationManager;
    use ryujinx_horizon::services::nvdrv::{NvDrv, nv_result};
    use ryujinx_horizon::services::syncpoints::{GpuSyncpoints, WaitResult};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A counting callback: bumps `counter` when fired.
    fn counting_callback(counter: &Arc<AtomicU32>) -> Box<dyn FnOnce() + Send> {
        let counter = Arc::clone(counter);
        Box::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
        })
    }

    #[test]
    fn register_then_increment_fires_exactly_once_through_the_manager() {
        let manager = Arc::new(SynchronizationManager::new());
        let sp = GpuBackedSyncpoints::new(Arc::clone(&manager));
        let fired = Arc::new(AtomicU32::new(0));

        let handle = sp.register_callback(3, 2, counting_callback(&fired));
        assert!(handle.is_some(), "below threshold: waiter queued");

        // Increments arriving through the *manager* (the GPU side) fire the
        // waiter registered through the adapter -- one shared counter set.
        manager.increment_syncpoint(3);
        assert_eq!(fired.load(Ordering::SeqCst), 0, "value 1 < threshold 2");
        manager.increment_syncpoint(3);
        assert_eq!(fired.load(Ordering::SeqCst), 1, "threshold reached");
        manager.increment_syncpoint(3);
        assert_eq!(
            fired.load(Ordering::SeqCst),
            1,
            "auto-unregistered after firing"
        );
    }

    #[test]
    fn register_past_threshold_fires_inline_and_returns_none() {
        let sp = GpuBackedSyncpoints::new(Arc::new(SynchronizationManager::new()));
        sp.increment(0);
        sp.increment(0); // value = 2

        let fired = Arc::new(AtomicU32::new(0));
        let handle = sp.register_callback(0, 2, counting_callback(&fired));
        assert!(handle.is_none(), "C# returns null when Value >= threshold");
        assert_eq!(fired.load(Ordering::SeqCst), 1, "callback invoked inline");
        sp.increment(0);
        assert_eq!(fired.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn register_on_invalid_syncpoint_fires_inline() {
        let sp = GpuBackedSyncpoints::new(Arc::new(SynchronizationManager::new()));
        let fired = Arc::new(AtomicU32::new(0));
        let handle = sp.register_callback(MAX_HARDWARE_SYNCPOINTS, 1, counting_callback(&fired));
        assert!(handle.is_none());
        assert_eq!(fired.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn unregister_prevents_firing() {
        let sp = GpuBackedSyncpoints::new(Arc::new(SynchronizationManager::new()));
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
        sp.unregister_callback(MAX_HARDWARE_SYNCPOINTS, handle);
    }

    #[test]
    fn unregister_leaves_other_waiters_intact() {
        // Register A then B on the same syncpoint, fire a third waiter first
        // (which `swap_remove`-reorders the manager's waiter list), then
        // unregister A. B must still fire and A must not -- the adapter's
        // cell-emptying unregister is immune to the manager's index reuse.
        let manager = Arc::new(SynchronizationManager::new());
        let sp = GpuBackedSyncpoints::new(Arc::clone(&manager));
        let early = Arc::new(AtomicU32::new(0));
        let cancelled = Arc::new(AtomicU32::new(0));
        let kept = Arc::new(AtomicU32::new(0));

        sp.register_callback(2, 1, counting_callback(&early))
            .expect("queued");
        let cancel_me = sp
            .register_callback(2, 2, counting_callback(&cancelled))
            .expect("queued");
        sp.register_callback(2, 2, counting_callback(&kept))
            .expect("queued");

        manager.increment_syncpoint(2); // fires (and reorders past) the early waiter
        assert_eq!(early.load(Ordering::SeqCst), 1);

        sp.unregister_callback(2, cancel_me);
        manager.increment_syncpoint(2);
        assert_eq!(
            cancelled.load(Ordering::SeqCst),
            0,
            "unregistered waiter silent"
        );
        assert_eq!(kept.load(Ordering::SeqCst), 1, "sibling waiter unaffected");
    }

    #[test]
    fn increment_register_race_loses_no_callback() {
        // One thread increments through the manager while another registers a
        // waiter per threshold through the adapter; the manager's registration
        // lock guarantees each fires exactly once (inline or on increment).
        const N: u32 = 1000;
        let manager = Arc::new(SynchronizationManager::new());
        let sp = Arc::new(GpuBackedSyncpoints::new(Arc::clone(&manager)));
        let fired = Arc::new(AtomicU32::new(0));

        let incrementer = std::thread::spawn(move || {
            for _ in 0..N {
                manager.increment_syncpoint(0);
            }
        });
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
    fn callback_may_reregister_without_deadlocking() {
        // A threshold fire dispatches outside the manager's waiter lock, so
        // the callback may re-enter the adapter and register another waiter.
        let sp = Arc::new(GpuBackedSyncpoints::new(Arc::new(
            SynchronizationManager::new(),
        )));
        let second_fired = Arc::new(AtomicU32::new(0));

        let chained = {
            let sp = Arc::clone(&sp);
            let second_fired = Arc::clone(&second_fired);
            Box::new(move || {
                sp.register_callback(4, 2, counting_callback(&second_fired));
            })
        };
        sp.register_callback(4, 1, chained).expect("queued");

        sp.increment(4);
        assert_eq!(second_fired.load(Ordering::SeqCst), 0);
        sp.increment(4);
        assert_eq!(second_fired.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn inline_fire_may_reregister_without_deadlocking() {
        // The manager invokes the already-past-threshold callback while
        // holding its (non-reentrant) waiter lock; the adapter defers the real
        // callback until after that call returns, so re-entering the same
        // syncpoint from an inline fire cannot deadlock.
        let sp = Arc::new(GpuBackedSyncpoints::new(Arc::new(
            SynchronizationManager::new(),
        )));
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

    #[test]
    fn increment_observer_sees_gpu_side_increments_before_waiters_do() {
        let manager = Arc::new(SynchronizationManager::new());
        let sp = Arc::new(GpuBackedSyncpoints::new(Arc::clone(&manager)));
        let last = Arc::new(AtomicU32::new(0));
        let (observed, source) = (Arc::clone(&last), Arc::downgrade(&sp));
        sp.set_increment_observer(Arc::new(move |id, value| {
            if id == 5 {
                assert_eq!(source.upgrade().and_then(|sp| sp.read(id)), Some(value));
                observed.store(value, Ordering::SeqCst);
            }
        }));

        assert_eq!(sp.increment(5), Some(1));
        assert_eq!(last.load(Ordering::SeqCst), 1);
        assert_eq!(sp.increment(MAX_HARDWARE_SYNCPOINTS), None);

        let seen_by_waiter = Arc::new(AtomicU32::new(0));
        let (seen, published) = (Arc::clone(&seen_by_waiter), Arc::clone(&last));
        sp.register_callback(
            5,
            2,
            Box::new(move || seen.store(published.load(Ordering::SeqCst), Ordering::SeqCst)),
        )
        .expect("queued");
        // The way the GPU advances it: on the manager, not through the adapter.
        manager.increment_syncpoint(5);
        assert_eq!(last.load(Ordering::SeqCst), 2);
        assert_eq!(seen_by_waiter.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn adapter_reads_increments_and_waits_through_the_real_manager() {
        let manager = Arc::new(SynchronizationManager::new());
        let sp = GpuBackedSyncpoints::new(Arc::clone(&manager));

        assert_eq!(sp.read(7), Some(0));
        assert_eq!(
            sp.wait(7, 1),
            WaitResult::Pending,
            "threshold not yet reached"
        );
        assert_eq!(sp.increment(7), Some(1));
        assert_eq!(
            sp.wait(7, 1),
            WaitResult::Signalled,
            "advanced to the threshold"
        );
        // The advance is visible through the shared manager (the host-side view).
        assert_eq!(manager.get_syncpoint_value(7), 1);
        // Out-of-range ids never block and read as absent.
        assert_eq!(sp.read(MAX_HARDWARE_SYNCPOINTS), None);
        assert_eq!(sp.wait(MAX_HARDWARE_SYNCPOINTS, 5), WaitResult::Signalled);
    }

    #[test]
    fn nvdrv_drives_the_real_gpu_syncpoints_over_ioctls() {
        // The full seam: `nvdrv`'s GPU channel + ctrl device, backed by the real
        // `SynchronizationManager`. A `SubmitGpfifo` advances the GPU's syncpoint;
        // a `SyncptRead` on the ctrl device reads that very value back from the
        // shared manager -- the same counter the host GPU would advance.
        let manager = Arc::new(SynchronizationManager::new());
        let backend: Arc<dyn GpuSyncpoints> =
            Arc::new(GpuBackedSyncpoints::new(Arc::clone(&manager)));
        let mut nv = NvDrv::new().with_syncpoints(backend);

        let gpu = nv.open("/dev/nvhost-gpu").expect("open gpu");
        // SubmitGpfifo with FenceIncrement (flags@12 = 1<<1) -> fence{id, value=2}
        // (C# advances the syncpoint by 2). Code magic byte 0x48 (NvHostMagic)
        // selects the channel SubmitGpfifo ioctl.
        let mut buf = [0u8; 24];
        buf[8..12].copy_from_slice(&16u32.to_le_bytes());
        buf[12..16].copy_from_slice(&(1u32 << 1).to_le_bytes()); // FenceIncrement
        assert_eq!(nv.ioctl(gpu, 0x4808, &mut buf), nv_result::SUCCESS);
        let fence_id = u32::from_le_bytes(buf[16..20].try_into().unwrap());
        assert_eq!(
            u32::from_le_bytes(buf[20..24].try_into().unwrap()),
            2,
            "real syncpoint advanced"
        );

        // The host-side view sees the same advance.
        assert_eq!(manager.get_syncpoint_value(fence_id), 2);

        // The ctrl device reads that syncpoint's value back from the real manager.
        let ctrl = nv.open("/dev/nvhost-ctrl").unwrap();
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&fence_id.to_le_bytes());
        assert_eq!(nv.ioctl(ctrl, 0x14, &mut buf), nv_result::SUCCESS);
        assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), 2);
    }
}
