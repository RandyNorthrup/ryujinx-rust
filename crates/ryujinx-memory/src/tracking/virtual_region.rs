// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Virtual region for the non-overlapping range list.
//!
//! Mirrors C# `VirtualRegion` and `AbstractRegion`.

use std::sync::Arc;

use parking_lot::Mutex;

use super::MemoryTrackingInner;
use super::region_handle::RegionHandleState;
use crate::enums::MemoryPermission;
use crate::range::AddressRange;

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
    size: Mutex<u64>,
    guest: bool,
    /// Last protection applied to this region.
    ///
    /// Mirrors C# `_lastPermission`; starts as `Invalid` so the first
    /// `UpdateProtection` always reprotects.
    last_permission: Mutex<MemoryPermission>,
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
            size: Mutex::new(size),
            guest,
            last_permission: Mutex::new(last_permission),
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
    #[must_use]
    pub fn size(&self) -> u64 {
        *self.size.lock()
    }

    /// End address. Mirrors C# `AbstractRegion.EndAddress`.
    #[must_use]
    pub fn end_address(&self) -> u64 {
        self.address + *self.size.lock()
    }

    /// Add a handle to this region. Mirrors C# `Handles.Add(...)` in
    /// `RegionHandle.InitializeRegions` / `VirtualRegion.Split`.
    pub fn add_handle(&self, handle: Arc<RegionHandleState>) {
        self.handles.lock().push(handle);
    }

    /// Snapshot the handle list.
    ///
    /// Mirrors C# `Signal`'s "copy the handles list in case it changes"
    /// behavior: the C# code copies lazily before running a pre-action; the
    /// Rust port always iterates a snapshot so no per-region lock is held
    /// while handle callbacks run.
    pub(crate) fn handles_snapshot(&self) -> Vec<Arc<RegionHandleState>> {
        self.handles.lock().clone()
    }

    /// Returns `true` if any non-exempt handle on this region has a pending or
    /// in-flight `pre_action` that must run outside `tracking_lock`.
    #[must_use]
    pub(crate) fn any_pending_or_inflight_pre_action(&self, exempt_id: Option<i32>) -> bool {
        self.handles.lock().iter().any(|h| {
            exempt_id.is_none_or(|id| h.id() != id) && h.has_pending_or_inflight_pre_action()
        })
    }

    /// Signal that a memory access occurred in this region, then recompute
    /// the region protection.
    ///
    /// Mirrors C# `VirtualRegion.Signal`.
    pub fn signal(
        &self,
        address: u64,
        size: u64,
        write: bool,
        exempt_id: Option<i32>,
        tracking: &MemoryTrackingInner,
    ) {
        for handle in &self.handles_snapshot() {
            if exempt_id.is_none_or(|id| handle.id() != id) {
                handle.signal(address, size, write);
            }
        }

        self.update_protection(tracking);
    }

    /// Signal a precise memory access.
    ///
    /// Mirrors C# `VirtualRegion.SignalPrecise`: protection is only updated
    /// when at least one handle fell back to the regular signal handler.
    pub fn signal_precise(
        &self,
        address: u64,
        size: u64,
        write: bool,
        exempt_id: Option<i32>,
        tracking: &MemoryTrackingInner,
    ) {
        let mut all_precise = true;

        for handle in &self.handles_snapshot() {
            if exempt_id.is_none_or(|id| handle.id() != id) {
                all_precise &= handle.signal_precise(address, size, write);
            }
        }

        // Only update protection if a regular signal handler was called.
        // This allows precise actions to skip reprotection costs if they
        // want (they can still do it manually).
        if !all_precise {
            self.update_protection(tracking);
        }
    }

    /// Signal that this region has been mapped or unmapped.
    ///
    /// Mirrors C# `VirtualRegion.SignalMappingChanged`.
    pub fn signal_mapping_changed(&self, mapped: bool) {
        *self.last_permission.lock() = MemoryPermission::INVALID;

        if !self.guest {
            for handle in &self.handles_snapshot() {
                handle.signal_mapping_changed(mapped);
            }
        }
    }

    /// Gets the strictest permission that the child handles demand.
    ///
    /// Mirrors C# `VirtualRegion.GetRequiredPermission` (assumes the tracking
    /// lock has been obtained).
    #[must_use]
    pub fn get_required_permission(&self) -> MemoryPermission {
        // Start with Read/Write, each handle can strip off permissions as
        // necessary.
        let mut result = MemoryPermission::READ_WRITE;

        for handle in self.handles.lock().iter() {
            result &= handle.required_permission();
            if result.is_empty() {
                return result;
            }
        }

        result
    }

    /// Whether `permission` is the protection last applied to this region.
    pub(crate) fn has_permission(&self, permission: MemoryPermission) -> bool {
        *self.last_permission.lock() == permission
    }

    /// Computes and records any protection change for this virtual region
    /// without calling `tracking_reprotect` yet. Returns
    /// `Some((address, size, permission, guest))` when the permission changed so
    /// multi-page callers holding `tracking_lock` can coalesce contiguous
    /// identical updates into a single OS `mprotect`/`VirtualProtect` call.
    pub(crate) fn update_protection_deferred(&self) -> Option<(u64, u64, MemoryPermission, bool)> {
        let permission = self.get_required_permission();

        let changed = {
            let mut last = self.last_permission.lock();
            if *last == permission {
                false
            } else {
                *last = permission;
                true
            }
        };

        if changed {
            Some((self.address, self.size(), permission, self.guest))
        } else {
            None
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

        // Drop the handles guard before recomputing protection:
        // `get_required_permission` re-locks the handle list (in C# the list
        // is only guarded by the reentrant `TrackingLock`).
        let is_empty = {
            let mut handles = self.handles.lock();
            handles.retain(|h| !Arc::ptr_eq(h, handle));
            handles.is_empty()
        };

        self.update_protection(tracking);

        if is_empty {
            tracking.remove_virtual(self);
        }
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
            *self.last_permission.lock(),
        ));

        *self.size.lock() = split_address - self.address;

        // The new region inherits all of our parents.
        let handles = self.handles_snapshot();
        new_region.handles.lock().clone_from(&handles);
        for parent in &handles {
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
        *self.size.lock()
    }
}
