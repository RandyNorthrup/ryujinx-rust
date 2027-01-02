// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Virtual region for the non-overlapping range list.
//!
//! Mirrors C# `VirtualRegion` and `AbstractRegion`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use parking_lot::Mutex;

use super::InlineBuf;
use super::MemoryTrackingInner;
use super::region_handle::RegionHandleState;
use crate::enums::MemoryPermission;
use crate::range::AddressRange;

/// Outcome of attempting the zero-allocation, zero-`Arc`-clone fast signal path
/// on a [`VirtualRegion`].
pub enum FastSignalOutcome {
    /// All non-exempt handles were signaled in place; contains any deferred
    /// protection update to apply after releasing `regions_lock`.
    Handled(Option<(u64, u64, MemoryPermission, bool)>),
    /// At least one non-exempt handle requires the callback or unlocked
    /// `pre_action` fallback path (no state was modified).
    NeedsFallback,
}

/// Stack-backed handle snapshot for single-region `precise == true` events.
///
/// Avoids heap allocation up to 8 non-exempt handles, skips cloning exempt
/// handles, and avoids `InlineBuf` overhead for 0 or 1 handle.
pub enum PreciseHandlesSnapshot {
    /// No non-exempt handles are attached to the region.
    Empty,
    /// Exactly one non-exempt handle (the common single-buffer case).
    One(Arc<RegionHandleState>),
    /// Two or more non-exempt handles (inline up to 8 before spilling).
    Many(InlineBuf<Arc<RegionHandleState>, 8>),
    /// At least one non-exempt handle has a pending/in-flight `pre_action`
    /// that must execute outside `tracking_lock`.
    HasPreAction,
}

/// A region of virtual memory tracked for dirty-page detection.
///
/// Stored in the tracking's non-overlapping region list and linked
/// bidirectionally to one or more region handles (their shared
/// [`RegionHandleState`]).
///
/// Mirrors C# `VirtualRegion` (including the `AbstractRegion` base). The C#
/// class stores a `_tracking` back-reference; the Rust port instead passes
/// `&MemoryTrackingInner` into the methods that need it, avoiding a strong
/// `Arc` cycle between the tracking root and its region lists.
pub struct VirtualRegion {
    address: u64,
    /// Mutable because [`Self::split`] shrinks the low half in place
    /// (C# `AbstractRegion.Size` has a protected setter).
    ///
    /// Stored atomically so `partition_point` binary searches via
    /// [`Self::end_address`] and [`Self::size`] perform zero mutex locks.
    size: AtomicU64,
    guest: bool,
    /// Last protection applied to this region (`MemoryPermission::bits()`).
    ///
    /// Mirrors C# `_lastPermission`; starts as `Invalid` so the first
    /// `UpdateProtection` always reprotects. Stored atomically so permission
    /// checks and updates perform zero mutex locks.
    last_permission: AtomicU8,
    /// Handles attached to this region. Mirrors C# `VirtualRegion.Handles`.
    handles: Mutex<Vec<Arc<RegionHandleState>>>,
}

impl VirtualRegion {
    /// Create a new virtual region. Mirrors the C# constructor with the
    /// default `lastPermission = MemoryPermission.Invalid`.
    pub const fn new(address: u64, size: u64, guest: bool) -> Self {
        Self::with_permission(address, size, guest, MemoryPermission::INVALID)
    }

    /// Create a new virtual region with an explicit last permission.
    ///
    /// Mirrors the C# constructor's `lastPermission` parameter (used by
    /// `Split`, which passes the parent's `_lastPermission` on).
    pub const fn with_permission(
        address: u64,
        size: u64,
        guest: bool,
        last_permission: MemoryPermission,
    ) -> Self {
        Self {
            address,
            size: AtomicU64::new(size),
            guest,
            last_permission: AtomicU8::new(last_permission.bits()),
            handles: Mutex::new(Vec::new()),
        }
    }

    /// Whether this region is for guest-side tracking. Mirrors C# `Guest`.
    #[must_use]
    pub const fn guest(&self) -> bool {
        self.guest
    }

    /// The base address. Mirrors C# `AbstractRegion.Address`.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// The region size. Mirrors C# `AbstractRegion.Size`.
    #[inline]
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size.load(Ordering::Acquire)
    }

    /// End address. Mirrors C# `AbstractRegion.EndAddress`.
    #[inline]
    #[must_use]
    pub fn end_address(&self) -> u64 {
        self.address + self.size.load(Ordering::Acquire)
    }

    /// Last protection applied to this region.
    #[inline]
    #[must_use]
    pub fn last_permission(&self) -> MemoryPermission {
        MemoryPermission::from_bits_retain(self.last_permission.load(Ordering::Acquire))
    }

    /// Add a handle to this region. Mirrors C# `Handles.Add(...)` in
    /// `RegionHandle.InitializeRegions` / `VirtualRegion.Split`.
    pub fn add_handle(&self, handle: Arc<RegionHandleState>) {
        self.handles.lock().push(handle);
    }

    /// Return the sole handle attached to this region without snapshotting
    /// multi-handle lists.
    #[inline]
    pub(crate) fn sole_handle(&self) -> Option<Arc<RegionHandleState>> {
        let handles = self.handles.lock();
        if handles.len() == 1 {
            Some(Arc::clone(&handles[0]))
        } else {
            None
        }
    }

    /// Snapshot the handle list into a stack-backed buffer (inline up to 8).
    ///
    /// Mirrors C# `Signal`'s "copy the handles list in case it changes"
    /// behavior: the C# code copies lazily before running a pre-action; the
    /// Rust port always iterates a snapshot so no per-region lock is held
    /// while handle callbacks run.
    pub(crate) fn handles_snapshot(&self) -> InlineBuf<Arc<RegionHandleState>, 8> {
        let mut snapshot = InlineBuf::new();
        for handle in self.handles.lock().iter() {
            snapshot.push(Arc::clone(handle));
        }
        snapshot
    }

    /// Snapshot non-exempt handles for a single-region `precise == true` event.
    ///
    /// Avoids heap allocation (up to 8 handles) and skips `Arc` clones when
    /// any non-exempt handle has an in-flight `pre_action` (matching
    /// `sole_handle` and the slow path where `try_signal_precise_only` runs
    /// before pending `pre_action`s).
    pub(crate) fn snapshot_precise_handles(
        &self,
        exempt_id: Option<i32>,
    ) -> PreciseHandlesSnapshot {
        let handles = self.handles.lock();
        let snapshot = if handles.len() == 1 {
            let h = &handles[0];
            if exempt_id.is_some_and(|id| h.id() == id) {
                PreciseHandlesSnapshot::Empty
            } else if h.has_inflight_pre_action() {
                PreciseHandlesSnapshot::HasPreAction
            } else {
                PreciseHandlesSnapshot::One(Arc::clone(h))
            }
        } else if handles
            .iter()
            .any(|h| exempt_id.is_none_or(|id| h.id() != id) && h.has_inflight_pre_action())
        {
            PreciseHandlesSnapshot::HasPreAction
        } else {
            let mut first: Option<&Arc<RegionHandleState>> = None;
            let mut many: Option<InlineBuf<Arc<RegionHandleState>, 8>> = None;
            for h in &*handles {
                if exempt_id.is_some_and(|id| h.id() == id) {
                    continue;
                }
                if let Some(ref mut buf) = many {
                    buf.push(Arc::clone(h));
                } else if let Some(prev) = first.take() {
                    let mut buf = InlineBuf::new();
                    buf.push(Arc::clone(prev));
                    buf.push(Arc::clone(h));
                    many = Some(buf);
                } else {
                    first = Some(h);
                }
            }
            match (many, first) {
                (Some(buf), _) => PreciseHandlesSnapshot::Many(buf),
                (None, Some(only)) => PreciseHandlesSnapshot::One(Arc::clone(only)),
                (None, None) => PreciseHandlesSnapshot::Empty,
            }
        };
        drop(handles);
        snapshot
    }

    /// Check whether every non-exempt handle on this region is eligible for
    /// [`Self::try_signal_fast`].
    #[must_use]
    pub(crate) fn is_fast_signal_eligible(&self, write: bool, exempt_id: Option<i32>) -> bool {
        let handles = self.handles.lock();
        handles.iter().all(|h| {
            exempt_id.is_some_and(|id| h.id() == id)
                || (!h.has_pending_or_inflight_pre_action()
                    && (!write || (!h.has_on_dirty() && !h.has_custom_parent_signal())))
        })
    }

    /// Attempt the lock-free-callback fast path for a non-precise memory event
    /// on this region without heap allocations or `Arc` clones.
    ///
    /// Caller MUST hold `tracking_lock` and MUST NOT invoke callbacks or
    /// reprotect while holding `regions_lock`; any deferred protection update
    /// is returned to be applied after dropping `regions_lock`.
    pub(crate) fn try_signal_fast(&self, write: bool, exempt_id: Option<i32>) -> FastSignalOutcome {
        let handles = self.handles.lock();
        let eligible = handles.iter().all(|h| {
            exempt_id.is_some_and(|id| h.id() == id)
                || (!h.has_pending_or_inflight_pre_action()
                    && (!write || (!h.has_on_dirty() && !h.has_custom_parent_signal())))
        });
        if !eligible {
            return FastSignalOutcome::NeedsFallback;
        }

        if write {
            for handle in handles.iter() {
                if exempt_id.is_none_or(|id| handle.id() != id) {
                    handle.signal_write_fast();
                }
            }
        }

        FastSignalOutcome::Handled(self.update_protection_deferred_from_handles(&handles))
    }

    /// Returns `true` if any non-exempt handle on this region has a pending or
    /// in-flight `pre_action` that must run outside `tracking_lock`.
    #[must_use]
    pub(crate) fn any_pending_or_inflight_pre_action(&self, exempt_id: Option<i32>) -> bool {
        self.handles.lock().iter().any(|h| {
            exempt_id.is_none_or(|id| h.id() != id) && h.has_pending_or_inflight_pre_action()
        })
    }

    /// Signal the handles that a memory access occurred in this region.
    /// Returns `true` if the caller has to recompute the region protection.
    ///
    /// Mirrors C# `VirtualRegion.Signal` and `VirtualRegion.SignalPrecise`,
    /// minus the protection update, which the caller batches across regions
    /// once every callback has run.
    #[must_use]
    pub(crate) fn signal_handles(
        &self,
        address: u64,
        size: u64,
        write: bool,
        precise: bool,
        exempt_id: Option<i32>,
    ) -> bool {
        let mut all_precise = precise;

        for handle in self.handles_snapshot() {
            if exempt_id.is_none_or(|id| handle.id() != id) {
                if precise {
                    all_precise &= handle.signal_precise(address, size, write);
                } else {
                    handle.signal(address, size, write);
                }
            }
        }

        // Only update protection if a regular signal handler was called.
        // This allows precise actions to skip reprotection costs if they
        // want (they can still do it manually).
        !all_precise
    }

    /// Signal that this region has been mapped or unmapped.
    ///
    /// Mirrors C# `VirtualRegion.SignalMappingChanged`.
    pub fn signal_mapping_changed(&self, mapped: bool) {
        self.last_permission
            .store(MemoryPermission::INVALID.bits(), Ordering::Release);

        if !self.guest {
            for handle in self.handles_snapshot() {
                handle.signal_mapping_changed(mapped);
            }
        }
    }

    /// Gets the strictest permission that the child handles demand.
    ///
    /// Mirrors C# `VirtualRegion.GetRequiredPermission` (assumes the tracking
    /// lock has been obtained).
    fn required_permission_for_handles(handles: &[Arc<RegionHandleState>]) -> MemoryPermission {
        // Start with Read/Write, each handle can strip off permissions as
        // necessary.
        let mut result = MemoryPermission::READ_WRITE;

        for handle in handles {
            result &= handle.required_permission();
            if result.is_empty() {
                return result;
            }
        }

        result
    }

    /// Whether `permission` is the protection last applied to this region.
    #[inline]
    pub(crate) fn has_permission(&self, permission: MemoryPermission) -> bool {
        self.last_permission.load(Ordering::Acquire) == permission.bits()
    }

    /// Whether [`Self::update_protection_deferred`] would change the protection
    /// (assumes the tracking lock has been obtained).
    pub(crate) fn is_protection_outdated(&self) -> bool {
        let permission = Self::required_permission_for_handles(&self.handles.lock());
        !self.has_permission(permission)
    }

    fn update_protection_deferred_from_handles(
        &self,
        handles: &[Arc<RegionHandleState>],
    ) -> Option<(u64, u64, MemoryPermission, bool)> {
        let permission = Self::required_permission_for_handles(handles);
        let new_bits = permission.bits();

        if self.last_permission.load(Ordering::Acquire) == new_bits {
            return None;
        }
        if self.last_permission.swap(new_bits, Ordering::AcqRel) == new_bits {
            None
        } else {
            Some((self.address, self.size(), permission, self.guest))
        }
    }

    /// Computes and records any protection change for this virtual region
    /// without calling `tracking_reprotect` yet. Returns
    /// `Some((address, size, permission, guest))` when the permission changed so
    /// multi-page callers holding `tracking_lock` can coalesce contiguous
    /// identical updates into a single OS `mprotect`/`VirtualProtect` call.
    pub(crate) fn update_protection_deferred(&self) -> Option<(u64, u64, MemoryPermission, bool)> {
        let handles = self.handles.lock();
        self.update_protection_deferred_from_handles(&handles)
    }

    /// Lock-free fast path for [`Self::update_protection_deferred`] when the
    /// caller already holds `tracking_lock` and knows at least one attached
    /// mapped handle currently demands [`MemoryPermission::NONE`] (armed or
    /// in-flight `pre_action`).
    ///
    /// Because `MemoryPermission::NONE` is the absorbing element of `&`, the
    /// required permission of this region is guaranteed to be `NONE` without
    /// locking `self.handles`. Returns `None` immediately when `last_permission`
    /// is already `NONE` (skipping redundant `mprotect` syscalls on shared
    /// pages).
    #[inline]
    pub(crate) fn force_none_protection_deferred(
        &self,
    ) -> Option<(u64, u64, MemoryPermission, bool)> {
        let none_bits = MemoryPermission::NONE.bits();
        if self.last_permission.load(Ordering::Acquire) == none_bits {
            return None;
        }
        if self.last_permission.swap(none_bits, Ordering::AcqRel) == none_bits {
            None
        } else {
            Some((
                self.address,
                self.size(),
                MemoryPermission::NONE,
                self.guest,
            ))
        }
    }

    /// Updates the protection for this virtual region. Returns `true` if the
    /// protection changed.
    ///
    /// Mirrors C# `VirtualRegion.UpdateProtection`.
    pub fn update_protection(&self, tracking: &MemoryTrackingInner) -> bool {
        if let Some((addr, size, permission, guest)) = self.update_protection_deferred() {
            tracking.protect_virtual_region(addr, size, permission, guest);
            true
        } else {
            false
        }
    }

    /// Removes a handle from this virtual region. If there are no handles
    /// left, this virtual region is removed from the tracking's region list.
    ///
    /// Mirrors C# `VirtualRegion.RemoveHandle`.
    pub fn remove_handle(&self, handle: &Arc<RegionHandleState>, tracking: &MemoryTrackingInner) {
        let _lock = tracking.tracking_lock.lock();

        let is_empty = self.detach_handle(handle);

        self.update_protection(tracking);

        if is_empty {
            tracking.remove_virtual(self);
        }
    }

    /// [`Self::remove_handle`] for callers that batch: the protection update is
    /// recorded in `pending`, and the caller removes this region from the
    /// tracking's region list when this returns `true` (no handles left).
    /// Caller MUST hold `tracking_lock`.
    pub(crate) fn remove_handle_deferred(
        &self,
        handle: &Arc<RegionHandleState>,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) -> bool {
        let is_empty = self.detach_handle(handle);
        pending.extend(self.update_protection_deferred());
        is_empty
    }

    /// Drop `handle` from the handle list, returning whether the list is now
    /// empty.
    ///
    /// Releases the list before returning because recomputing the protection
    /// locks it again (in C# the list is only guarded by the reentrant
    /// `TrackingLock`).
    fn detach_handle(&self, handle: &Arc<RegionHandleState>) -> bool {
        let mut handles = self.handles.lock();
        handles.retain(|h| !Arc::ptr_eq(h, handle));
        handles.is_empty()
    }

    /// Split this region into two around `split_address`.
    ///
    /// This region is shrunk to end at the split address, and a new region
    /// covering the high half is returned. The new region inherits all of
    /// this region's handles, and each handle is linked back to it.
    ///
    /// Mirrors C# `VirtualRegion.Split` (the caller inserts the returned
    /// region into the range list, as C# `NonOverlappingRangeList.Split`
    /// does).
    pub fn split(&self, split_address: u64) -> Arc<Self> {
        let new_region = Arc::new(Self::with_permission(
            split_address,
            self.end_address() - split_address,
            self.guest,
            self.last_permission(),
        ));

        self.size
            .store(split_address - self.address, Ordering::Release);

        // The new region inherits all of our parents.
        let handles = self.handles_snapshot();
        {
            let mut new_handles = new_region.handles.lock();
            new_handles.reserve(handles.len());
            for parent in handles.iter() {
                new_handles.push(Arc::clone(parent));
            }
        }
        for parent in handles {
            parent.add_child(Arc::clone(&new_region));
        }

        new_region
    }
}

impl AddressRange for VirtualRegion {
    fn address(&self) -> u64 {
        self.address
    }

    fn size(&self) -> u64 {
        self.size.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn atomic_size_and_last_permission_transitions() {
        let region = VirtualRegion::new(0x1000, 0x4000, true);
        assert_eq!(region.address(), 0x1000);
        assert_eq!(region.size(), 0x4000);
        assert_eq!(region.end_address(), 0x5000);
        assert_eq!(region.last_permission(), MemoryPermission::INVALID);
        assert!(region.has_permission(MemoryPermission::INVALID));
        assert_eq!(AddressRange::size(&region), 0x4000);

        // First deferred update transitions INVALID -> READ_WRITE (no handles).
        assert_eq!(
            region.update_protection_deferred(),
            Some((0x1000, 0x4000, MemoryPermission::READ_WRITE, true))
        );
        assert_eq!(region.last_permission(), MemoryPermission::READ_WRITE);
        assert!(region.has_permission(MemoryPermission::READ_WRITE));
        // Second call with unchanged permission is a no-op.
        assert_eq!(region.update_protection_deferred(), None);

        // Splitting shrinks the low half atomically and copies last_permission to the high half.
        let high = region.split(0x3000);
        assert_eq!(region.size(), 0x2000);
        assert_eq!(region.end_address(), 0x3000);
        assert_eq!(AddressRange::size(&region), 0x2000);
        assert_eq!(high.address(), 0x3000);
        assert_eq!(high.size(), 0x2000);
        assert_eq!(high.end_address(), 0x5000);
        assert_eq!(high.last_permission(), MemoryPermission::READ_WRITE);

        // Mapping change resets last_permission back to INVALID atomically.
        region.signal_mapping_changed(false);
        assert_eq!(region.last_permission(), MemoryPermission::INVALID);
        assert!(region.has_permission(MemoryPermission::INVALID));
        assert_eq!(
            region.update_protection_deferred(),
            Some((0x1000, 0x2000, MemoryPermission::READ_WRITE, true))
        );
    }

    #[test]
    fn concurrent_lock_free_size_and_permission_reads() {
        let region = Arc::new(VirtualRegion::with_permission(
            0x10000,
            0x8000,
            true,
            MemoryPermission::READ,
        ));
        let start = Arc::new(Barrier::new(3));

        let r1 = Arc::clone(&region);
        let b1 = Arc::clone(&start);
        let reader_a = std::thread::spawn(move || {
            b1.wait();
            for _ in 0..2000 {
                let sz = r1.size();
                let end = r1.end_address();
                assert!(sz == 0x8000 || sz == 0x4000);
                assert!(end == 0x18000 || end == 0x14000);
                let perm = r1.last_permission();
                assert!(
                    perm == MemoryPermission::READ
                        || perm == MemoryPermission::READ_WRITE
                        || perm == MemoryPermission::INVALID
                );
            }
        });

        let r2 = Arc::clone(&region);
        let b2 = Arc::clone(&start);
        let writer = std::thread::spawn(move || {
            b2.wait();
            let high = r2.split(0x14000);
            assert_eq!(high.address(), 0x14000);
            assert_eq!(high.size(), 0x4000);
            for _ in 0..500 {
                r2.signal_mapping_changed(true);
                let _ = r2.update_protection_deferred();
            }
        });

        start.wait();
        reader_a.join().expect("reader_a");
        writer.join().expect("writer");
        assert_eq!(region.size(), 0x4000);
        assert_eq!(region.end_address(), 0x14000);
    }
}
