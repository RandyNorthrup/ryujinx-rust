// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Single region tracking handle.
//!
//! Mirrors C# `RegionHandle` and `IRegionHandle`.
//!
//! The C# `RegionHandle` is a garbage-collected object that is linked
//! bidirectionally with its `VirtualRegion`s. The Rust port keeps the public
//! [`RegionHandle`] a by-value type (returned to callers such as the GPU
//! buffer/texture caches) by splitting the handle into a thin owner wrapper
//! plus a shared [`RegionHandleState`]: the state is `Arc`-shared with every
//! [`VirtualRegion`] the handle covers, so `virtual_memory_event` signals
//! reach the handle's dirty flag and actions. Dropping the wrapper mirrors
//! C# `RegionHandle.Dispose`, unlinking the state from all regions.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::{Condvar, Mutex, RwLock};

use super::MemoryTrackingInner;
use super::concurrent_bitmap::ConcurrentBitmap;
use super::flags::RegionFlags;
use super::signals::{PreciseRegionSignal, RegionSignal};
use super::virtual_region::VirtualRegion;
use crate::enums::MemoryPermission;

/// Check count threshold to consider a handle "infrequently dirtied".
///
/// Mirrors C# `RegionHandle.CheckCountForInfrequent`.
const CHECK_COUNT_FOR_INFREQUENT: i32 = 3;

/// Consecutive dirty/consume cycles to make a handle volatile.
///
/// Mirrors C# `RegionHandle.VolatileThreshold`.
const VOLATILE_THRESHOLD: i32 = 5;

/// Highest volatile count at which a neighboring query may still consume a
/// page's dirty state early.
///
/// The first consumption of a new handle always counts as consecutive, so `1`
/// says nothing yet about how often the page is written.
const MAX_CONSUME_AHEAD_VOLATILE_COUNT: i32 = 1;

/// Shared (clonable) form of a region signal callback.
///
/// C# delegates are reference types that can be handed to several handles at
/// once (`SmartMultiRegionHandle.SplitHandle`, `MultiRegionHandle`
/// inheritance); the Rust port stores the boxed [`RegionSignal`] behind an
/// `Arc` for the same reason.
pub type SharedRegionSignal = Arc<dyn Fn(u64, u64) + Send + Sync>;

/// Shared (clonable) form of a precise region signal callback.
type SharedPreciseRegionSignal = Arc<dyn Fn(u64, u64, bool) -> bool + Send + Sync>;

/// Shared predicate deciding whether a host access to exactly `(address, size)`
/// has to run the armed `pre_action` first.
///
/// Host accesses are signalled in software with their exact extent and go
/// through the unprotected backing alias, so one that misses every byte the
/// `pre_action` guards may leave it armed instead of flushing the whole page.
pub type SharedHostFlushFilter = Arc<dyn Fn(u64, u64) -> bool + Send + Sync>;

/// A `pre_action` work item prepared under `tracking_lock` and executed (or
/// awaited, when another thread already popped the action) outside
/// `tracking_lock` so blocking GPU readbacks never stall `GPU.MainThread`.
pub struct UnlockedPreAction {
    handle: Arc<RegionHandleState>,
    action: Option<(SharedRegionSignal, u64, u64)>,
}

impl UnlockedPreAction {
    /// Execute the popped `pre_action` (with panic-safe in-flight completion)
    /// or wait until the thread running it finishes, returning the owning
    /// handle so the caller can guarantee forward progress on guest page faults.
    pub fn run(self) -> Arc<RegionHandleState> {
        if let Some((action, addr, sz)) = self.action {
            struct FlightGuard(Arc<RegionHandleState>);
            impl Drop for FlightGuard {
                fn drop(&mut self) {
                    let mut count = self.0.pre_action_done.0.lock();
                    *count = count.saturating_sub(1);
                    self.0.pre_action_in_flight.fetch_sub(1, Ordering::AcqRel);
                    if *count == 0 {
                        self.0.pre_action_done.1.notify_all();
                    }
                }
            }
            let _guard = FlightGuard(Arc::clone(&self.handle));
            action(addr, sz);
        } else {
            let mut count = self.handle.pre_action_done.0.lock();
            while *count > 0 {
                self.handle.pre_action_done.1.wait(&mut count);
            }
        }
        self.handle
    }
}

/// The dirty flag location: a bit inside a (possibly shared) bitmap.
///
/// Mirrors the C# `Bitmap` + `DirtyBit` field pair; wrapped in one lock so
/// [`RegionHandleState::replace_bitmap`] can swap both atomically.
struct DirtyBit {
    bitmap: Arc<ConcurrentBitmap>,
    bit: usize,
}

/// Interior state of a [`RegionHandle`], shared with the [`VirtualRegion`]s
/// the handle is registered on.
///
/// Mirrors the instance fields of C# `RegionHandle`; the C# `_regions`,
/// `_guestRegions` and `_allRegions` lists are merged into the single
/// [`Self::regions`] list because every C# use site other than `AddChild`
/// iterates `_allRegions` (the guest split is recovered from
/// `VirtualRegion::guest`).
pub struct RegionHandleState {
    // Addresses
    address: u64,
    size: u64,
    real_address: u64,
    real_size: u64,

    id: i32,
    unmapped: AtomicBool,

    /// Mirrors C# `SequenceNumber` (used by `SmartMultiRegionHandle`'s
    /// sequenced query for deduplication).
    sequence_number: AtomicI32,

    // Dirty state (bit in a possibly shared bitmap)
    dirty_bit: RwLock<DirtyBit>,

    // Volatile state
    check_count: AtomicI32,
    volatile_count: AtomicI32,
    is_volatile: AtomicBool,

    // Actions
    pre_action: Mutex<Option<SharedRegionSignal>>,
    /// Lock-free mirror of `pre_action.is_some()`.
    ///
    /// C# `RequiredPermission` reads the `_preAction` field without taking
    /// `_preActionLock`; the Rust equivalent needs this atomic so
    /// `required_permission` never touches the `pre_action` mutex (which may
    /// be held by `register_action` while it recomputes protection).
    has_pre_action: AtomicBool,
    /// Number of threads currently executing a popped `pre_action` outside
    /// `tracking_lock`. Keeps `required_permission()` at `NONE` until every
    /// in-flight flush completes and lets concurrent faulting threads wait
    /// without holding the global `tracking_lock`.
    pre_action_in_flight: AtomicU32,
    pre_action_done: (Mutex<u32>, Condvar),
    precise_action: Mutex<Option<SharedPreciseRegionSignal>>,
    /// Optional exact-extent predicate for host accesses (see
    /// [`SharedHostFlushFilter`]).
    host_flush_filter: OnceLock<SharedHostFlushFilter>,

    /// Actions fired when the dirty flag transitions to set.
    /// Mirrors the C# `OnDirty` event (`RegisterDirtyEvent`).
    on_dirty: Mutex<Vec<Arc<dyn Fn() + Send + Sync>>>,

    /// Parent multi-region handle write notification.
    /// Mirrors C# `Parent?.SignalWrite()` (invoked on every write signal).
    parent_signal: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,

    /// All virtual regions this handle is registered on (host and guest).
    /// Mirrors C# `_allRegions`.
    regions: Mutex<Vec<Arc<VirtualRegion>>>,

    /// Tracking back-reference (for reprotection and the tracking lock).
    /// Mirrors C# `_tracking`.
    tracking: Arc<MemoryTrackingInner>,
}

impl RegionHandleState {
    /// Handle ID. Mirrors C# `Id`.
    #[must_use]
    pub const fn id(&self) -> i32 {
        self.id
    }

    /// Whether this handle's region is dirty. Mirrors C# `Dirty` (getter).
    #[must_use]
    pub fn dirty(&self) -> bool {
        let dirty_bit = self.dirty_bit.read();
        dirty_bit.bitmap.is_set(dirty_bit.bit)
    }

    /// Set or clear the dirty flag. Mirrors C# `Dirty` (setter).
    pub fn set_dirty(&self, value: bool) {
        let dirty_bit = self.dirty_bit.read();
        dirty_bit.bitmap.set(dirty_bit.bit, value);
    }

    /// Real (unaligned) end address. Mirrors C# `RealEndAddress`.
    #[must_use]
    const fn real_end_address(&self) -> u64 {
        self.real_address + self.real_size
    }

    /// Get the required permission for this handle's region.
    ///
    /// Mirrors C# `RequiredPermission`.
    #[must_use]
    pub fn required_permission(&self) -> MemoryPermission {
        // If this is unmapped, allow reprotecting as RW as it can't be
        // dirtied. This is required for the partial unmap cases where part
        // of the data are still being accessed.
        if self.unmapped.load(Ordering::Acquire) {
            return MemoryPermission::READ_WRITE;
        }

        if self.has_pre_action.load(Ordering::Acquire)
            || self.pre_action_in_flight.load(Ordering::Acquire) != 0
        {
            return MemoryPermission::NONE;
        }

        if self.dirty() {
            MemoryPermission::READ_WRITE
        } else {
            MemoryPermission::READ
        }
    }

    /// Take (consume) the pre-action, keeping the `has_pre_action` mirror in
    /// sync. Mirrors C# `Interlocked.Exchange(ref _preAction, null)`.
    fn take_pre_action(&self) -> Option<SharedRegionSignal> {
        let mut guard = self.pre_action.lock();
        let action = guard.take();
        if action.is_some() {
            self.has_pre_action.store(false, Ordering::Release);
        }
        drop(guard);
        action
    }

    /// Whether this handle either has a pending `pre_action` or another thread
    /// is currently running one unlocked.
    #[inline]
    #[must_use]
    pub fn has_pending_or_inflight_pre_action(&self) -> bool {
        self.has_pre_action.load(Ordering::Acquire)
            || self.pre_action_in_flight.load(Ordering::Acquire) != 0
    }

    /// Clear a `pre_action` that was concurrently re-armed by `GPU.MainThread`
    /// while this handle's unlocked `pre_action` was already executing, so the
    /// faulting guest page is guaranteed to lift from `MemoryPermission::NONE`
    /// and allow the faulting instruction to retire without livelocking.
    ///
    /// Must only be called under `tracking_lock` after an unlocked `pre_action`
    /// on this handle has completed.
    #[inline]
    pub fn clear_rearmed_pre_action_if_idle(&self) {
        if self.pre_action_in_flight.load(Ordering::Acquire) == 0
            && self.has_pre_action.load(Ordering::Acquire)
        {
            let _ = self.take_pre_action();
        }
    }

    /// Clear this handle's pending `pre_action` if idle and `should_clear()`
    /// holds without applying OS page protection updates yet. Returns `true`
    /// if a `pre_action` was cleared.
    pub(crate) fn clear_pre_action_flag_if_idle(&self, should_clear: &dyn Fn() -> bool) -> bool {
        if !self.has_pre_action.load(Ordering::Acquire)
            || self.pre_action_in_flight.load(Ordering::Acquire) != 0
        {
            return false;
        }
        let mut guard = self.pre_action.lock();
        if guard.is_some()
            && self.pre_action_in_flight.load(Ordering::Acquire) == 0
            && should_clear()
        {
            *guard = None;
            drop(guard);
            self.has_pre_action.store(false, Ordering::Release);
            true
        } else {
            drop(guard);
            false
        }
    }

    /// Clear this handle's pending `pre_action` if no `pre_action` is currently
    /// in flight and `should_clear()` returns `true` (checked while holding
    /// `self.pre_action` so a concurrent `register_action_shared` after a newer
    /// GPU modification can never be lost), then restore page protection on all
    /// covered regions.
    pub fn clear_pre_action_if_idle(&self, should_clear: &dyn Fn() -> bool) -> bool {
        let cleared = self.clear_pre_action_flag_if_idle(should_clear);
        if cleared {
            let _lock = self.tracking.tracking_lock.lock();
            for region in self.regions.lock().iter() {
                region.update_protection(&self.tracking);
            }
        }
        cleared
    }

    /// Runs `precise_action` if present (under `tracking_lock`), returning
    /// `true` if the precise action handled the access and regular signaling
    /// should be skipped.
    pub fn try_signal_precise_only(&self, address: u64, size: u64, write: bool) -> bool {
        if !self.unmapped.load(Ordering::Acquire) {
            let action = self.precise_action.lock().clone();
            if let Some(action) = action {
                if action(address, size, write) {
                    return true;
                }
            }
        }
        false
    }

    /// Pops any pending `pre_action` (marking it in-flight under
    /// `tracking_lock`) or detects an in-flight `pre_action` started by another
    /// thread, returning a work item to execute/wait on after releasing
    /// `tracking_lock`.
    ///
    /// When `full_region` is `true` (a hardware page-fault event where the OS
    /// is about to lift `MemoryPermission::NONE` on the entire enclosing
    /// `VirtualRegion`), any armed `pre_action` on this handle must fire across
    /// `[real_address, real_end_address)` even if the faulting byte fell on a
    /// sibling sub-page allocation in the same OS page — otherwise lifting page
    /// protection would leave the handle's GPU data unflushed forever.
    ///
    /// When `full_region` is `false` (software host tracking event), a
    /// non-overlapping access on the same page leaves `pre_action` armed so
    /// subsequent reads of this handle still trigger the flush. The same holds
    /// for an overlapping access that the handle's [`SharedHostFlushFilter`]
    /// clears.
    pub fn prepare_unlocked_pre_action(
        self: &Arc<Self>,
        address: u64,
        size: u64,
        full_region: bool,
    ) -> Option<UnlockedPreAction> {
        if self.unmapped.load(Ordering::Acquire) {
            self.take_pre_action();
            return None;
        }

        let (flush_addr, flush_size) = if full_region {
            (self.real_address, self.real_size)
        } else {
            let max_address = address.max(self.real_address);
            let min_end_address = address.saturating_add(size).min(self.real_end_address());
            if min_end_address <= max_address {
                return None;
            }
            if self.host_access_skips_flush(max_address, min_end_address - max_address) {
                return None;
            }
            (max_address, min_end_address - max_address)
        };

        if flush_size > 0 {
            if let Some(action) = self.take_pre_action() {
                let mut count = self.pre_action_done.0.lock();
                *count += 1;
                self.pre_action_in_flight.fetch_add(1, Ordering::Release);
                drop(count);
                return Some(UnlockedPreAction {
                    handle: Arc::clone(self),
                    action: Some((action, flush_addr, flush_size)),
                });
            }
        }

        if self.pre_action_in_flight.load(Ordering::Acquire) != 0 {
            return Some(UnlockedPreAction {
                handle: Arc::clone(self),
                action: None,
            });
        }

        None
    }

    /// Whether a host access to exactly `[address, address + size)` can leave
    /// the armed `pre_action` in place.
    ///
    /// Never true while a `pre_action` is running: its bytes may not have
    /// reached guest memory yet, so the access has to wait for it.
    fn host_access_skips_flush(&self, address: u64, size: u64) -> bool {
        self.has_pre_action.load(Ordering::Acquire)
            && self.pre_action_in_flight.load(Ordering::Acquire) == 0
            && self
                .host_flush_filter
                .get()
                .is_some_and(|needs_flush| !needs_flush(address, size))
    }

    /// Applies the write-dirtying half of [`Self::signal`] after any unlocked
    /// `pre_action` has finished.
    pub fn complete_write_signal(&self, write: bool) {
        if self.unmapped.load(Ordering::Acquire) || !write {
            return;
        }
        let old_dirty = self.dirty();
        self.set_dirty(true);
        if !old_dirty {
            let callbacks = self.on_dirty.lock().clone();
            for callback in &callbacks {
                callback();
            }
        }
        let parent = self.parent_signal.lock().clone();
        if let Some(parent) = parent {
            parent();
        }
    }

    /// Signal that a memory action occurred within this handle's virtual
    /// regions.
    ///
    /// Mirrors C# `RegionHandle.Signal`. Divergences:
    /// - C# temporarily exits `TrackingLock` while the pre-action runs; the
    ///   Rust tracking lock is a `ReentrantMutex` held further up the stack,
    ///   so it stays held. Same-thread reentrancy (a pre-action calling
    ///   `reprotect`/`register_action`) still works, and the C# guarantee
    ///   that a concurrent signal waits for an in-progress flush is provided
    ///   by the tracking lock itself.
    /// - The action is invoked with the access range clamped to the handle's
    ///   real range only when the two actually intersect; C# computes the
    ///   same clamp without the intersection check, which would wrap on a
    ///   non-intersecting page-aligned access.
    pub fn signal(&self, address: u64, size: u64, write: bool) {
        // If this handle was already unmapped (even if just partially),
        // then we have nothing to do until it is mapped again.
        // The pre-action should be still consumed to avoid flushing on remap.
        if self.unmapped.load(Ordering::Acquire) {
            self.take_pre_action();
            return;
        }

        // Limit the range to within this handle before consuming `pre_action`
        // so non-overlapping accesses on the same OS page never discard it.
        let max_address = address.max(self.real_address);
        let min_end_address = address.saturating_add(size).min(self.real_end_address());
        if min_end_address > max_address {
            if let Some(action) = self.take_pre_action() {
                action(max_address, min_end_address - max_address);
            }
        }

        if write {
            let old_dirty = self.dirty();
            self.set_dirty(true);
            if !old_dirty {
                // Mirrors C# `OnDirty?.Invoke()`. Snapshot so callbacks run
                // without holding the list lock.
                let callbacks = self.on_dirty.lock().clone();
                for callback in &callbacks {
                    callback();
                }
            }

            // Mirrors C# `Parent?.SignalWrite()` (on every write).
            let parent = self.parent_signal.lock().clone();
            if let Some(parent) = parent {
                parent();
            }
        }
    }

    /// Signal a precise memory access. Returns `true` if a precise action was
    /// performed and returned `true`.
    ///
    /// Mirrors C# `RegionHandle.SignalPrecise`.
    pub fn signal_precise(&self, address: u64, size: u64, write: bool) -> bool {
        if !self.unmapped.load(Ordering::Acquire) {
            let action = self.precise_action.lock().clone();
            if let Some(action) = action {
                if action(address, size, write) {
                    return true;
                }
            }
        }

        self.signal(address, size, write);

        false
    }

    /// Signal that this handle has been mapped or unmapped.
    ///
    /// Mirrors C# `RegionHandle.SignalMappingChanged`.
    pub fn signal_mapping_changed(&self, mapped: bool) {
        if self.unmapped.load(Ordering::Acquire) == mapped {
            self.unmapped.store(!mapped, Ordering::Release);

            if !mapped {
                self.clear_volatile();
                self.set_dirty(false);
            }
        }
    }

    /// Add a child virtual region to this handle.
    ///
    /// Mirrors C# `RegionHandle.AddChild` (the single merged region list
    /// replaces the C# `_regions`/`_guestRegions`/`_allRegions` triple).
    pub fn add_child(&self, region: Arc<VirtualRegion>) {
        self.regions.lock().push(region);
    }

    /// Clear the volatile state of this handle.
    ///
    /// Mirrors C# `RegionHandle.ClearVolatile`.
    fn clear_volatile(&self) {
        self.volatile_count.store(0, Ordering::Relaxed);
        self.is_volatile.store(false, Ordering::Relaxed);
    }

    /// Install a shared `pre_action` without applying OS page protection
    /// updates yet. Returns `true` if no action was previously installed.
    pub(crate) fn set_pre_action_shared_flag(&self, action: SharedRegionSignal) -> bool {
        self.clear_volatile();

        let mut guard = self.pre_action.lock();
        let last_was_none = guard.replace(action).is_none();
        self.has_pre_action.store(true, Ordering::Release);
        drop(guard);
        last_was_none
    }

    /// Install a shared `pre_action` only when none is armed, without applying
    /// OS page protection updates yet. Returns `true` if it was installed.
    ///
    /// The armed check runs under the `pre_action` lock so it serializes with
    /// both `take_pre_action` and `clear_pre_action_flag_if_idle`: a thread
    /// that consumes or clears the armed action afterwards observes every GPU
    /// modification recorded before this call.
    pub(crate) fn arm_pre_action_shared_flag(&self, action: &SharedRegionSignal) -> bool {
        let mut guard = self.pre_action.lock();
        if guard.is_some() {
            return false;
        }
        self.clear_volatile();
        *guard = Some(Arc::clone(action));
        self.has_pre_action.store(true, Ordering::Release);
        drop(guard);
        true
    }

    /// Whether a query on a neighboring page may consume this handle's dirty
    /// state early.
    ///
    /// Pages showing volatile behavior are left alone so they keep building up
    /// their volatile state through their own queries.
    pub(crate) fn can_consume_ahead(&self) -> bool {
        self.dirty()
            && !self.unmapped.load(Ordering::Acquire)
            && !self.has_pending_or_inflight_pre_action()
            && !self.is_volatile.load(Ordering::Relaxed)
            && self.volatile_count.load(Ordering::Relaxed) <= MAX_CONSUME_AHEAD_VOLATILE_COUNT
    }

    /// Consume the dirty flag ahead of this page's own query and record the
    /// deferred protection updates, leaving the volatile heuristics untouched.
    /// Caller MUST hold `self.tracking.tracking_lock`.
    pub(crate) fn consume_ahead_deferred(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        self.set_dirty(false);
        self.update_regions_protection_deferred(pending);
    }

    /// Collect deferred protection updates for all virtual regions covered by
    /// this handle. Caller MUST hold `self.tracking.tracking_lock`.
    pub(crate) fn update_regions_protection_deferred(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        for region in self.regions.lock().iter() {
            if let Some(update) = region.update_protection_deferred() {
                pending.push(update);
            }
        }
    }

    /// Register an action (already in shared form) to perform when the
    /// tracked region is read or written.
    ///
    /// Mirrors C# `RegionHandle.RegisterAction`: when this installs an action
    /// where none was present, all regions are reprotected (to
    /// `MemoryPermission::NONE`) so any access signals.
    pub fn register_action_shared(&self, action: SharedRegionSignal) {
        if self.set_pre_action_shared_flag(action) {
            let _lock = self.tracking.tracking_lock.lock();
            for region in self.regions.lock().iter() {
                region.update_protection(&self.tracking);
            }
        }
    }

    /// Consume the dirty flag and record deferred region protection updates.
    /// Caller MUST hold `self.tracking.tracking_lock`.
    pub(crate) fn reprotect_deferred(
        &self,
        as_dirty: bool,
        consecutive_check: bool,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        if self.is_volatile.load(Ordering::Relaxed) {
            return;
        }

        self.set_dirty(as_dirty);

        let pending_start = pending.len();
        let mut protection_changed = false;
        {
            let regions = self.regions.lock();
            for region in regions.iter() {
                if let Some(update) = region.update_protection_deferred() {
                    protection_changed = true;
                    pending.push(update);
                }
            }
        }

        if !protection_changed {
            // Counteract the check count being incremented when this handle
            // was forced dirty. It doesn't count for protected write
            // tracking.
            self.check_count.fetch_sub(1, Ordering::Relaxed);
        } else if !as_dirty {
            let check_count = self.check_count.load(Ordering::Relaxed);

            if consecutive_check || (check_count > 0 && check_count < CHECK_COUNT_FOR_INFREQUENT) {
                if self.volatile_count.fetch_add(1, Ordering::Relaxed) + 1 >= VOLATILE_THRESHOLD
                    && !self.has_pre_action.load(Ordering::Acquire)
                {
                    self.is_volatile.store(true, Ordering::Relaxed);
                    // Latch dirty=true and restore READ_WRITE immediately so
                    // volatile pages stay writable (avoiding one extra hardware
                    // write fault) and remain visible in shared `dirty_bitmap`
                    // scans for multi-page `query_modified_seq` fast-exits.
                    self.set_dirty(true);
                    pending.truncate(pending_start);
                    for region in self.regions.lock().iter() {
                        if let Some(update) = region.update_protection_deferred() {
                            pending.push(update);
                        }
                    }
                    return;
                }
            } else {
                self.volatile_count.store(0, Ordering::Relaxed);
            }

            self.check_count.store(0, Ordering::Relaxed);
        }
    }

    /// Consume the dirty flag and reprotect all covered regions.
    ///
    /// Mirrors C# `RegionHandle.Reprotect(bool asDirty, bool consecutiveCheck)`.
    pub fn reprotect(&self, as_dirty: bool, consecutive_check: bool) {
        if self.is_volatile.load(Ordering::Relaxed) {
            return;
        }

        let mut pending = Vec::new();
        {
            let _lock = self.tracking.tracking_lock.lock();
            self.reprotect_deferred(as_dirty, consecutive_check, &mut pending);
            for (addr, size, perm, guest) in pending {
                self.tracking
                    .protect_virtual_region(addr, size, perm, guest);
            }
        }
    }
}

/// A tracking handle for a given region of virtual memory. The dirty flag is
/// updated whenever any changes are made, and an action can be performed when
/// the region is read or written.
///
/// Mirrors C# `RegionHandle`. Dropping the handle mirrors C# `Dispose`:
/// it unlinks from all covered virtual regions.
pub struct RegionHandle {
    state: Arc<RegionHandleState>,
}

impl RegionHandle {
    /// Create a new region handle with its own bitmap.
    ///
    /// The handle is registered with the given tracking object and will be
    /// notified of any changes to the specified region.
    ///
    /// Mirrors the C# `RegionHandle` constructor without a shared bitmap.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        tracking: Arc<MemoryTrackingInner>,
        address: u64,
        size: u64,
        real_address: u64,
        real_size: u64,
        id: i32,
        flags: RegionFlags,
        mapped: bool,
    ) -> Self {
        let bitmap = Arc::new(ConcurrentBitmap::new(1, mapped));
        Self::new_impl(
            tracking,
            address,
            size,
            real_address,
            real_size,
            bitmap,
            0,
            id,
            flags,
            mapped,
        )
    }

    /// Create a new region handle backed by a shared bitmap.
    ///
    /// Mirrors the C# `RegionHandle` constructor taking a `ConcurrentBitmap`
    /// and bit index (used by `MultiRegionHandle`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_bitmap(
        tracking: Arc<MemoryTrackingInner>,
        address: u64,
        size: u64,
        real_address: u64,
        real_size: u64,
        bitmap: Arc<ConcurrentBitmap>,
        bit: usize,
        id: i32,
        flags: RegionFlags,
        mapped: bool,
    ) -> Self {
        Self::new_impl(
            tracking,
            address,
            size,
            real_address,
            real_size,
            bitmap,
            bit,
            id,
            flags,
            mapped,
        )
    }

    /// Shared constructor body: builds the state and registers it on the
    /// covered virtual regions.
    ///
    /// Mirrors the tail of both C# constructors:
    /// `_regions = tracking.GetVirtualRegionsForHandle(...)`,
    /// `_guestRegions = GetGuestRegions(...)` and `InitializeRegions()`.
    #[allow(clippy::too_many_arguments)]
    fn new_impl(
        tracking: Arc<MemoryTrackingInner>,
        address: u64,
        size: u64,
        real_address: u64,
        real_size: u64,
        bitmap: Arc<ConcurrentBitmap>,
        bit: usize,
        id: i32,
        flags: RegionFlags,
        mapped: bool,
    ) -> Self {
        // Mirrors C# `Dirty = mapped` in the bitmap-based constructor (the
        // freshly created single-bit bitmap is already seeded).
        bitmap.set(bit, mapped);

        let state = Arc::new(RegionHandleState {
            address,
            size,
            real_address,
            real_size,
            id,
            unmapped: AtomicBool::new(!mapped),
            sequence_number: AtomicI32::new(0),
            dirty_bit: RwLock::new(DirtyBit { bitmap, bit }),
            check_count: AtomicI32::new(0),
            volatile_count: AtomicI32::new(0),
            is_volatile: AtomicBool::new(false),
            pre_action: Mutex::new(None),
            has_pre_action: AtomicBool::new(false),
            pre_action_in_flight: AtomicU32::new(0),
            pre_action_done: (Mutex::new(0), Condvar::new()),
            precise_action: Mutex::new(None),
            host_flush_filter: OnceLock::new(),
            on_dirty: Mutex::new(Vec::new()),
            parent_signal: Mutex::new(None),
            regions: Mutex::new(Vec::new()),
            tracking,
        });
        let tracking = &state.tracking;

        // Mirrors C# `GetVirtualRegionsForHandle` (host regions) plus
        // `GetGuestRegions` (guest regions, possibly widened for unaligned
        // access), then `InitializeRegions` linking both directions.
        let mut all_regions = tracking.get_virtual_regions_for_handle(address, size, false);

        let (guest_address, guest_size) = if flags.contains(RegionFlags::UNALIGNED_ACCESS) {
            tracking.get_unaligned_safe_region(address, size)
        } else {
            (address, size)
        };
        all_regions.extend(tracking.get_virtual_regions_for_handle(
            guest_address,
            guest_size,
            true,
        ));

        for region in &all_regions {
            region.add_handle(Arc::clone(&state));
        }
        *state.regions.lock() = all_regions;

        // Re-check mapping state after publishing to `virtual_regions` so a
        // concurrent lock-free `MemoryTracking::map`/`unmap` fast-path cannot
        // slip past this handle unnoticed.
        let mapped_now = tracking
            .memory_manager
            .is_range_mapped(real_address, real_size);
        if mapped_now != mapped {
            state.unmapped.store(!mapped_now, Ordering::Relaxed);
            if mapped_now {
                state.set_dirty(true);
            }
        }

        Self { state }
    }

    /// Handle ID. Mirrors C# `Id`.
    #[must_use]
    pub fn id(&self) -> i32 {
        self.state.id
    }

    /// Whether this handle's region is dirty. Mirrors C# `Dirty` (getter).
    #[must_use]
    pub fn dirty(&self) -> bool {
        self.state.dirty()
    }

    /// Set or clear the dirty flag. Mirrors C# `Dirty` (setter).
    pub fn set_dirty(&self, value: bool) {
        self.state.set_dirty(value);
    }

    /// Whether this handle is currently unmapped. Mirrors C# `Unmapped`.
    #[must_use]
    pub fn unmapped(&self) -> bool {
        self.state.unmapped.load(Ordering::Acquire)
    }

    /// Page-aligned address. Mirrors C# `Address`.
    #[must_use]
    pub fn address(&self) -> u64 {
        self.state.address
    }

    /// Page-aligned size. Mirrors C# `Size`.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.state.size
    }

    /// End of page-aligned range. Mirrors C# `EndAddress`.
    #[must_use]
    pub fn end_address(&self) -> u64 {
        self.state.address + self.state.size
    }

    /// Real (unaligned) address. Mirrors C# `RealAddress`.
    #[must_use]
    pub fn real_address(&self) -> u64 {
        self.state.real_address
    }

    /// Real (unaligned) size. Mirrors C# `RealSize`.
    #[must_use]
    pub fn real_size(&self) -> u64 {
        self.state.real_size
    }

    /// Real (unaligned) end address. Mirrors C# `RealEndAddress`.
    #[must_use]
    pub fn real_end_address(&self) -> u64 {
        self.state.real_end_address()
    }

    /// Sequence number for multi-region deduplication.
    /// Mirrors C# `SequenceNumber` (getter).
    #[must_use]
    pub fn sequence_number(&self) -> i32 {
        self.state.sequence_number.load(Ordering::Relaxed)
    }

    /// Set the sequence number. Mirrors C# `SequenceNumber` (setter).
    pub(crate) fn set_sequence_number(&self, value: i32) {
        self.state.sequence_number.store(value, Ordering::Relaxed);
    }

    /// Get the required permission for this handle's region.
    /// Mirrors C# `RequiredPermission`.
    #[must_use]
    pub fn required_permission(&self) -> MemoryPermission {
        self.state.required_permission()
    }

    /// Check if this handle is dirty, or if it is volatile (changes very
    /// often). Mirrors C# `DirtyOrVolatile`.
    #[must_use]
    pub fn dirty_or_volatile(&self) -> bool {
        self.state.check_count.fetch_add(1, Ordering::Relaxed);
        self.state.is_volatile.load(Ordering::Relaxed) || self.state.dirty()
    }

    /// Whether this handle has been promoted to volatile mode.
    #[inline]
    #[must_use]
    pub fn is_volatile(&self) -> bool {
        self.state.is_volatile.load(Ordering::Relaxed)
    }

    /// Record a clean sequenced check without writing once `check_count` has
    /// already reached `CHECK_COUNT_FOR_INFREQUENT`.
    #[inline]
    pub fn note_clean_check(&self) {
        if self.state.check_count.load(Ordering::Relaxed) < CHECK_COUNT_FOR_INFREQUENT {
            self.state.check_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Set the parent write-notification callback.
    ///
    /// Mirrors C# `Parent` (an `IMultiRegionHandle`): the callback stands in
    /// for `Parent?.SignalWrite()` and is invoked on every write signal.
    pub fn set_parent_dirty_signal(&self, signal: Box<dyn Fn() + Send + Sync>) {
        *self.state.parent_signal.lock() = Some(Arc::from(signal));
    }

    /// Whether a pre-action is currently registered.
    /// Mirrors reading C# `PreAction != null`.
    #[must_use]
    pub fn has_pre_action(&self) -> bool {
        self.state.has_pre_action.load(Ordering::Acquire)
    }

    /// Clone the registered pre-action without consuming it.
    /// Mirrors the C# internal `PreAction` getter.
    #[must_use]
    pub(crate) fn pre_action_shared(&self) -> Option<SharedRegionSignal> {
        self.state.pre_action.lock().clone()
    }

    /// Signal that a memory access occurred. Mirrors C# `Signal`.
    pub fn signal(&self, address: u64, size: u64, write: bool) {
        self.state.signal(address, size, write);
    }

    /// Signal a precise memory access. Returns `true` if handled by a
    /// precise action. Mirrors C# `SignalPrecise`.
    #[must_use]
    pub fn signal_precise(&self, address: u64, size: u64, write: bool) -> bool {
        self.state.signal_precise(address, size, write)
    }

    /// Force this handle to be dirty, without reprotecting.
    /// Mirrors C# `ForceDirty`.
    pub fn force_dirty(&self) {
        self.state.set_dirty(true);
    }

    /// Consume the dirty flag for this handle, and reprotect so it can be
    /// set on the next write.
    ///
    /// Mirrors C# `Reprotect(bool asDirty)`.
    pub fn reprotect(&self, as_dirty: bool) {
        self.state.reprotect(as_dirty, false);
    }

    /// Reprotect with an explicit consecutive-check flag.
    ///
    /// Mirrors C# `Reprotect(bool asDirty, bool consecutiveCheck)` (used by
    /// `MultiRegionHandle`'s sequenced query for volatile detection).
    pub(crate) fn reprotect_with_check(&self, as_dirty: bool, consecutive_check: bool) {
        self.state.reprotect(as_dirty, consecutive_check);
    }

    /// Access the owning [`MemoryTrackingInner`] for batched multi-region
    /// protection updates.
    #[inline]
    pub(crate) fn tracking(&self) -> &MemoryTrackingInner {
        &self.state.tracking
    }

    /// Deferred reprotect (caller MUST hold `tracking().tracking_lock`).
    pub(crate) fn reprotect_deferred(
        &self,
        as_dirty: bool,
        consecutive_check: bool,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        self.state
            .reprotect_deferred(as_dirty, consecutive_check, pending);
    }

    /// Install a shared `pre_action` without updating page protection yet.
    pub(crate) fn set_pre_action_shared_flag(&self, action: SharedRegionSignal) -> bool {
        self.state.set_pre_action_shared_flag(action)
    }

    /// Install a shared `pre_action` only if none is armed, without updating
    /// page protection yet.
    pub(crate) fn arm_pre_action_shared_flag(&self, action: &SharedRegionSignal) -> bool {
        self.state.arm_pre_action_shared_flag(action)
    }

    /// Whether a neighboring query may consume this handle's dirty state early.
    pub(crate) fn can_consume_ahead(&self) -> bool {
        self.state.can_consume_ahead()
    }

    /// Consume the dirty flag ahead of this handle's own query (caller MUST
    /// hold `tracking().tracking_lock`).
    pub(crate) fn consume_ahead_deferred(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        self.state.consume_ahead_deferred(pending);
    }

    /// Clear an idle `pre_action` without updating page protection yet.
    pub(crate) fn clear_pre_action_flag_if_idle(&self, should_clear: &dyn Fn() -> bool) -> bool {
        self.state.clear_pre_action_flag_if_idle(should_clear)
    }

    /// Collect deferred protection updates for this handle's regions
    /// (caller MUST hold `tracking().tracking_lock`).
    pub(crate) fn update_regions_protection_deferred(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        self.state.update_regions_protection_deferred(pending);
    }

    /// Register an action to perform when the tracked region is read or
    /// written. The action is automatically removed after it runs.
    ///
    /// Mirrors C# `RegisterAction`.
    pub fn register_action(&self, action: RegionSignal) {
        self.state.register_action_shared(Arc::from(action));
    }

    /// Register an already-shared action (see [`Self::register_action`]).
    ///
    /// Used where C# passes the same `RegionSignal` delegate to several
    /// handles (`MultiRegionHandle` inheritance, `SmartMultiRegionHandle`
    /// splitting).
    pub(crate) fn register_action_shared(&self, action: SharedRegionSignal) {
        self.state.register_action_shared(action);
    }

    /// Register an action to perform when a precise access occurs (one with
    /// exact address and size). If the action returns `true`, read/write
    /// tracking are skipped.
    ///
    /// Mirrors C# `RegisterPreciseAction`.
    pub fn register_precise_action(&self, action: PreciseRegionSignal) {
        *self.state.precise_action.lock() = Some(Arc::from(action));
    }

    /// Register the predicate deciding whether a host access with an exact
    /// extent has to run an armed `pre_action` first. Set once per handle;
    /// later registrations are ignored.
    pub fn register_host_flush_filter(&self, filter: SharedHostFlushFilter) {
        let _ = self.state.host_flush_filter.set(filter);
    }

    /// Register an action to perform when the region is written to. This
    /// action is not removed when it is called - it is called each time the
    /// dirty flag is set.
    ///
    /// Mirrors C# `RegisterDirtyEvent`.
    pub fn register_dirty_event(&self, action: Box<dyn Fn() + Send + Sync>) {
        self.state.on_dirty.lock().push(Arc::from(action));
    }

    /// Signal that this handle has been mapped or unmapped.
    /// Mirrors C# `SignalMappingChanged`.
    pub fn signal_mapping_changed(&self, mapped: bool) {
        self.state.signal_mapping_changed(mapped);
    }

    /// Check if this region overlaps with another.
    /// Mirrors C# `OverlapsWith`.
    #[must_use]
    pub fn overlaps_with(&self, address: u64, size: u64) -> bool {
        self.state.address < address + size && address < self.end_address()
    }

    /// Determines if this handle's memory range matches another exactly.
    /// Mirrors C# `RangeEquals`.
    #[must_use]
    pub fn range_equals(&self, other: &Self) -> bool {
        self.state.real_address == other.state.real_address
            && self.state.real_size == other.state.real_size
    }

    /// Clear this handle's pending `pre_action` if idle and `should_clear()` holds.
    pub fn clear_pre_action_if_idle(&self, should_clear: &dyn Fn() -> bool) -> bool {
        self.state.clear_pre_action_if_idle(should_clear)
    }

    /// Replace the bitmap and bit index used to track dirty state.
    ///
    /// Mirrors C# `ReplaceBitmap`. The tracking lock should be held when
    /// this is called, to ensure neither bitmap is modified.
    pub(crate) fn replace_bitmap(&self, bitmap: &Arc<ConcurrentBitmap>, bit: usize) {
        // Assumes the tracking lock is held, so nothing else can signal
        // right now.
        let mut guard = self.state.dirty_bit.write();

        let old_bitmap = Arc::clone(&guard.bitmap);
        let old_bit = guard.bit;

        bitmap.set(bit, old_bitmap.is_set(old_bit));

        guard.bitmap = Arc::clone(bitmap);
        guard.bit = bit;
        drop(guard);

        // Mirrors C# `Dirty |= oldBitmap.IsSet(oldBit)`.
        if old_bitmap.is_set(old_bit) {
            self.state.set_dirty(true);
        }
    }
}

impl Drop for RegionHandle {
    /// Mirrors C# `RegionHandle.Dispose`: within the tracking lock, this
    /// removes references from virtual regions (empty regions are removed
    /// from the tracking and their protection restored).
    fn drop(&mut self) {
        let tracking = Arc::clone(&self.state.tracking);
        let _lock = tracking.tracking_lock.lock();

        let regions: Vec<Arc<VirtualRegion>> = std::mem::take(&mut *self.state.regions.lock());
        for region in &regions {
            region.remove_handle(&self.state, &tracking);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracking::{MemoryTracking, TrackableMemory};

    struct MockMemory;

    impl TrackableMemory for MockMemory {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn tracking_reprotect(&self, _va: u64, _size: u64, _perm: MemoryPermission, _guest: bool) {}
    }

    fn make_tracking() -> MemoryTracking {
        MemoryTracking::new(Box::new(MockMemory), 4096, false)
    }

    #[test]
    fn new_handle_is_dirty_when_mapped() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        assert!(handle.dirty());
        assert!(!handle.unmapped());
    }

    #[test]
    fn force_dirty() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        handle.reprotect(false);
        assert!(!handle.dirty());
        handle.force_dirty();
        assert!(handle.dirty());
    }

    #[test]
    fn signal_write_sets_dirty() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        handle.reprotect(false);
        handle.signal(0x1000, 0x100, true);
        assert!(handle.dirty());
    }

    #[test]
    fn signal_read_does_not_dirty() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        handle.reprotect(false);
        handle.signal(0x1000, 0x100, false);
        assert!(!handle.dirty());
    }

    #[test]
    fn overlap_check() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x2000, 1, RegionFlags::NONE);
        assert!(handle.overlaps_with(0x2000, 0x100));
        assert!(!handle.overlaps_with(0x3000, 0x100));
    }

    #[test]
    fn mapping_changed() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        assert!(!handle.unmapped());
        handle.signal_mapping_changed(false);
        assert!(handle.unmapped());
        handle.signal_mapping_changed(true);
        assert!(!handle.unmapped());
    }

    #[test]
    fn range_equals_compares_real_range() {
        let tracking = make_tracking();
        let a = tracking.begin_tracking(0x1000, 0x800, 1, RegionFlags::NONE);
        let b = tracking.begin_tracking(0x1000, 0x800, 2, RegionFlags::NONE);
        let c = tracking.begin_tracking(0x1000, 0x400, 3, RegionFlags::NONE);
        assert!(a.range_equals(&b));
        assert!(!a.range_equals(&c));
    }

    #[test]
    fn dirty_event_fires_on_transition_only() {
        use std::sync::atomic::AtomicU32;

        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        handle.reprotect(false);

        let count = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&count);
        handle.register_dirty_event(Box::new(move || {
            c.fetch_add(1, Ordering::Relaxed);
        }));

        handle.signal(0x1000, 4, true);
        handle.signal(0x1000, 4, true);
        assert_eq!(count.load(Ordering::Relaxed), 1, "fires on transition only");

        handle.reprotect(false);
        handle.signal(0x1000, 4, true);
        assert_eq!(count.load(Ordering::Relaxed), 2, "fires again after clean");
    }

    /// Register a counting `pre_action` on `handle`.
    fn count_pre_action(handle: &RegionHandle) -> Arc<AtomicU32> {
        let calls = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&calls);
        handle.register_action(Box::new(move |_, _| {
            c.fetch_add(1, Ordering::Relaxed);
        }));
        calls
    }

    #[test]
    fn host_flush_filter_keeps_action_armed_for_unrelated_bytes() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        handle.reprotect(false);
        // Only `[0x1800, 0x1900)` needs flushing.
        handle.register_host_flush_filter(Arc::new(|addr: u64, size: u64| {
            addr < 0x1900 && 0x1800 < addr + size
        }));
        let calls = count_pre_action(&handle);

        // Host accesses that miss the guarded bytes skip the flush, but a
        // write still dirties the page.
        assert!(tracking.virtual_memory_event(0x1000, 0x10, false, false, None, false));
        assert!(!handle.dirty());
        assert!(tracking.virtual_memory_event(0x1000, 0x10, true, false, None, false));
        assert!(handle.dirty());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert!(handle.has_pre_action());

        // A host access touching them still flushes.
        assert!(tracking.virtual_memory_event(0x1880, 4, false, false, None, false));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!handle.has_pre_action());
    }

    #[test]
    fn guest_fault_ignores_host_flush_filter() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        handle.reprotect(false);
        handle.register_host_flush_filter(Arc::new(|_, _| false));
        let calls = count_pre_action(&handle);

        // Lifting the OS protection exposes the whole page, so the flush must
        // run no matter which byte faulted.
        assert!(tracking.virtual_memory_event(0x1000, 1, false, false, None, true));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn arming_keeps_an_already_armed_action() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        let action: SharedRegionSignal = Arc::new(|_, _| {});
        assert!(handle.arm_pre_action_shared_flag(&action));
        assert!(!handle.arm_pre_action_shared_flag(&action));
        assert!(handle.clear_pre_action_if_idle(&|| true));
        assert!(handle.arm_pre_action_shared_flag(&action));
    }
}
