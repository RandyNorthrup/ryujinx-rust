// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The HLE syncpoint min/max mirror behind `/dev/nvhost-ctrl`.
//!
//! Port of C# `Ryujinx.HLE/HOS/Services/Nv/NvDrvServices/NvHostCtrl/Types/`
//! `NvHostSyncPt.cs` (class `NvHostSyncpt`). It tracks, per hardware
//! syncpoint, the guest-visible pair:
//!
//! - `counter_min` -- the last GPU value the HLE observed (updated from the
//!   real GPU counter by [`NvHostSyncpt::update_min`]);
//! - `counter_max` -- the value the syncpoint is *promised* to reach once all
//!   submitted work retires (bumped at `SubmitGpfifo` time).
//!
//! plus the allocator state (`assigned`/`client_managed`) that hands
//! syncpoints to channels, with ids `26`/`27` reserved for `VBlank` and id `0`
//! kept as the invalid sentinel.
//!
//! One divergence runs through the whole module: C# reads and increments the
//! real GPU counter through `_device.Gpu.Synchronization`; this crate sits
//! below the graphics stack, so methods that need the GPU value take it as a
//! parameter (the caller reads it from
//! [`GpuSyncpoints::read`]) and
//! [`NvHostSyncpt::increment`] takes the [`GpuSyncpoints`] seam itself.

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use super::syncpoints::{GpuSyncpoints, MAX_SYNCPOINTS};

/// The `VBlank` 0 syncpoint id, reserved client-managed at construction.
/// Mirrors C# `NvHostSyncpt.VBlank0SyncpointId`.
pub const VBLANK0_SYNCPOINT_ID: u32 = 26;

/// The `VBlank` 1 syncpoint id, reserved client-managed at construction.
/// Mirrors C# `NvHostSyncpt.VBlank1SyncpointId`.
pub const VBLANK1_SYNCPOINT_ID: u32 = 27;

/// [`MAX_SYNCPOINTS`] as the `u32` the ioctl ABI uses for syncpoint ids
/// (C# `SynchronizationManager.MaxHardwareSyncpoints` cast to `uint`).
const MAX_SYNCPOINTS_U32: u32 = 192;
const _: () = assert!(MAX_SYNCPOINTS_U32 as usize == MAX_SYNCPOINTS);

/// The HLE syncpoint table: min/max counters plus the syncpoint allocator.
/// Port of C# `NvHostSyncpt` (`NvHostSyncPt.cs`).
///
/// Counters are `AtomicI32` mirroring C#'s `int[]` driven by `Interlocked`
/// arithmetic (all of it wrapping, as in C#'s unchecked context). The
/// `assigned`/`client_managed` flags are `AtomicBool`s guarded by
/// `allocator_lock` for allocate/release, while reads stay unlocked --
/// exactly C#'s `SyncpointAllocatorLock` usage.
#[derive(Debug)]
pub struct NvHostSyncpt {
    /// C# `_counterMin`: the last observed real GPU value per syncpoint.
    counter_min: [AtomicI32; MAX_SYNCPOINTS],
    /// C# `_counterMax`: the promised (submitted-work) value per syncpoint.
    counter_max: [AtomicI32; MAX_SYNCPOINTS],
    /// C# `_clientManaged`: whether the guest manages the syncpoint itself.
    client_managed: [AtomicBool; MAX_SYNCPOINTS],
    /// C# `_assigned`: whether the syncpoint is allocated.
    assigned: [AtomicBool; MAX_SYNCPOINTS],
    /// C# `_syncpointAllocatorLock`: serializes allocate/release scans.
    allocator_lock: parking_lot::Mutex<()>,
}

impl NvHostSyncpt {
    /// Create the syncpoint table with the `VBlank` syncpoints (26/27) reserved
    /// client-managed. Mirrors the C# `NvHostSyncpt` constructor
    /// (`NvHostSyncPt.cs:22-33`).
    #[must_use]
    pub fn new() -> Self {
        let this = Self {
            counter_min: std::array::from_fn(|_| AtomicI32::new(0)),
            counter_max: std::array::from_fn(|_| AtomicI32::new(0)),
            client_managed: std::array::from_fn(|_| AtomicBool::new(false)),
            assigned: std::array::from_fn(|_| AtomicBool::new(false)),
            allocator_lock: parking_lot::Mutex::new(()),
        };
        this.reserve_syncpoint_locked(VBLANK0_SYNCPOINT_ID, true);
        this.reserve_syncpoint_locked(VBLANK1_SYNCPOINT_ID, true);
        this
    }

    /// Mark `id` assigned with the given management mode; the caller holds
    /// [`Self::allocator_lock`] (or, at construction, is the only owner).
    /// Mirrors C# `ReserveSyncpointLocked` (`NvHostSyncPt.cs:35-44`).
    ///
    /// # Panics
    /// Panics if `id` is out of range or already assigned (C# throws
    /// `ArgumentOutOfRangeException`).
    fn reserve_syncpoint_locked(&self, id: u32, is_client_managed: bool) {
        assert!(
            id < MAX_SYNCPOINTS_U32 && !self.assigned[id as usize].load(Ordering::SeqCst),
            "syncpoint {id} out of range or already reserved"
        );
        self.assigned[id as usize].store(true, Ordering::SeqCst);
        self.client_managed[id as usize].store(is_client_managed, Ordering::SeqCst);
    }

    /// Allocate the lowest free syncpoint id, scanning from 1 (0 is the
    /// invalid sentinel; 26/27 are pre-reserved). Returns 0 when every
    /// syncpoint is assigned -- C# logs an error and returns 0, and callers
    /// treat it as failure. Mirrors C# `AllocateSyncpoint`
    /// (`NvHostSyncPt.cs:46-63`).
    #[must_use]
    pub fn allocate_syncpoint(&self, is_client_managed: bool) -> u32 {
        {
            let _guard = self.allocator_lock.lock();
            for id in 1..MAX_SYNCPOINTS_U32 {
                if !self.assigned[id as usize].load(Ordering::SeqCst) {
                    self.reserve_syncpoint_locked(id, is_client_managed);
                    return id;
                }
            }
        }

        tracing::error!("Cannot allocate a new syncpoint!");

        0
    }

    /// Free syncpoint `id` and snap its counters to the current real GPU
    /// value (via [`Self::set_syncpoint_min_equal_syncpoint_max`]). Releasing
    /// id 0 is a no-op. Mirrors C# `ReleaseSyncpoint` (`NvHostSyncPt.cs:65-84`);
    /// `current_gpu_value` replaces C#'s internal GPU read (see the module
    /// docs).
    ///
    /// # Panics
    /// Panics if `id` is out of range or not assigned (C# throws
    /// `ArgumentOutOfRangeException`).
    pub fn release_syncpoint(&self, id: u32, current_gpu_value: u32) {
        if id == 0 {
            return;
        }

        let _guard = self.allocator_lock.lock();
        assert!(
            id < MAX_SYNCPOINTS_U32 && self.assigned[id as usize].load(Ordering::SeqCst),
            "syncpoint {id} out of range or not assigned"
        );
        self.assigned[id as usize].store(false, Ordering::SeqCst);
        self.client_managed[id as usize].store(false, Ordering::SeqCst);

        self.set_syncpoint_min_equal_syncpoint_max(id, current_gpu_value);
    }

    /// Whether syncpoint `id` is currently assigned. Unlocked read of the C#
    /// `_assigned` flag (a Rust-side accessor; C# reads the private field
    /// directly where needed).
    #[must_use]
    pub fn is_syncpoint_allocated(&self, id: u32) -> bool {
        id < MAX_SYNCPOINTS_U32 && self.assigned[id as usize].load(Ordering::SeqCst)
    }

    /// Store the real GPU value into both `counter_min` and `counter_max`.
    /// Mirrors C# `SetSyncpointMinEqualSyncpointMax` (`NvHostSyncPt.cs:86-93`),
    /// with `current_gpu_value` standing in for C#'s `ReadSyncpointValue(id)`
    /// GPU read (see the module docs).
    ///
    /// # Panics
    /// Panics if `id >= MAX_SYNCPOINTS` (C# throws).
    pub fn set_syncpoint_min_equal_syncpoint_max(&self, id: u32, current_gpu_value: u32) {
        assert!(id < MAX_SYNCPOINTS_U32, "syncpoint {id} out of range");

        let value = self.update_min(id, current_gpu_value);

        self.counter_max[id as usize].store(as_i32(value), Ordering::SeqCst);
    }

    /// The last observed real GPU value (C# `ReadSyncpointMinValue`,
    /// `NvHostSyncPt.cs:100-103`).
    ///
    /// # Panics
    /// Panics if `id >= MAX_SYNCPOINTS` (C# throws `IndexOutOfRangeException`).
    #[must_use]
    pub fn read_syncpoint_min_value(&self, id: u32) -> u32 {
        as_u32(self.counter_min[id as usize].load(Ordering::SeqCst))
    }

    /// The promised (submitted-work) value (C# `ReadSyncpointMaxValue`,
    /// `NvHostSyncPt.cs:105-108`).
    ///
    /// # Panics
    /// Panics if `id >= MAX_SYNCPOINTS` (C# throws `IndexOutOfRangeException`).
    #[must_use]
    pub fn read_syncpoint_max_value(&self, id: u32) -> u32 {
        as_u32(self.counter_max[id as usize].load(Ordering::SeqCst))
    }

    /// Whether the guest manages this syncpoint itself; out-of-range ids are
    /// not client-managed. Mirrors C# `IsClientManaged`
    /// (`NvHostSyncPt.cs:110-118`).
    fn is_client_managed(&self, id: u32) -> bool {
        if id >= MAX_SYNCPOINTS_U32 {
            return false;
        }
        self.client_managed[id as usize].load(Ordering::SeqCst)
    }

    /// Increment syncpoint `id`: bump `counter_max` first when client-managed,
    /// then increment the real GPU counter. Mirrors C# `Increment`
    /// (`NvHostSyncPt.cs:120-128`); the GPU increment goes through the
    /// [`GpuSyncpoints`] seam instead of C#'s direct
    /// `_device.Gpu.Synchronization.IncrementSyncpoint(id)` (an out-of-range
    /// id is absorbed by the seam where C# would throw).
    pub fn increment(&self, id: u32, syncpoints: &dyn GpuSyncpoints) {
        if self.is_client_managed(id) {
            self.increment_syncpoint_max_one(id);
        }
        syncpoints.increment(id as usize);
    }

    /// Store `current_gpu_value` into `counter_min` and return it. Mirrors C#
    /// `UpdateMin` (`NvHostSyncPt.cs:130-137`), which reads the value from the
    /// GPU `SynchronizationManager` itself; here the caller supplies it from
    /// [`GpuSyncpoints::read`] (see the module docs). C# `ReadSyncpointValue`
    /// (`NvHostSyncPt.cs:95-98`) is an alias of this.
    ///
    /// # Panics
    /// Panics if `id >= MAX_SYNCPOINTS` (C# throws `IndexOutOfRangeException`).
    #[must_use]
    pub fn update_min(&self, id: u32, current_gpu_value: u32) -> u32 {
        self.counter_min[id as usize].store(as_i32(current_gpu_value), Ordering::SeqCst);

        current_gpu_value
    }

    /// Bump `counter_min` by one (wrapping). Mirrors C# `IncrementSyncpointMin`
    /// (`NvHostSyncPt.cs:144-147`, `Interlocked.Increment`).
    ///
    /// # Panics
    /// Panics if `id >= MAX_SYNCPOINTS` (C# throws `IndexOutOfRangeException`).
    pub fn increment_syncpoint_min(&self, id: u32) {
        self.counter_min[id as usize].fetch_add(1, Ordering::SeqCst);
    }

    /// Bump `counter_max` by `count` single increments, returning the value
    /// after the last one; `count == 0` returns the current max unchanged.
    /// Mirrors C# `IncrementSyncpointMaxExt` (`NvHostSyncPt.cs:149-164`)
    /// exactly -- including the quirk that a *negative* `count` skips the loop
    /// and returns the initial `result` of 0 without touching any counter.
    ///
    /// # Panics
    /// Panics if `id >= MAX_SYNCPOINTS` (C# throws `IndexOutOfRangeException`).
    #[must_use]
    pub fn increment_syncpoint_max_ext(&self, id: u32, count: i32) -> u32 {
        if count == 0 {
            return self.read_syncpoint_max_value(id);
        }

        let mut result = 0;
        for _ in 0..count {
            result = self.increment_syncpoint_max_one(id);
        }

        result
    }

    /// Bump `counter_max` by one (wrapping), returning the new value. Mirrors
    /// the private C# `IncrementSyncpointMax(uint)` (`NvHostSyncPt.cs:166-169`).
    ///
    /// # Panics
    /// Panics if `id >= MAX_SYNCPOINTS` (C# throws `IndexOutOfRangeException`).
    fn increment_syncpoint_max_one(&self, id: u32) -> u32 {
        as_u32(self.counter_max[id as usize].fetch_add(1, Ordering::SeqCst)).wrapping_add(1)
    }

    /// Bump `counter_max` by `incrs` (wrapping), returning the new value.
    /// Mirrors the public C# `IncrementSyncpointMax(uint, uint)`
    /// (`NvHostSyncPt.cs:171-174`, `Interlocked.Add` of `(int)incrs`).
    ///
    /// # Panics
    /// Panics if `id >= MAX_SYNCPOINTS` (C# throws `IndexOutOfRangeException`).
    #[must_use]
    pub fn increment_syncpoint_max(&self, id: u32, incrs: u32) -> u32 {
        as_u32(self.counter_max[id as usize].fetch_add(as_i32(incrs), Ordering::SeqCst))
            .wrapping_add(incrs)
    }

    /// Whether the fence `(id, threshold)` has expired given the stored
    /// min/max counters. Mirrors C# `IsSyncpointExpired`
    /// (`NvHostSyncPt.cs:176-179`).
    ///
    /// # Panics
    /// Panics if `id >= MAX_SYNCPOINTS` (C# throws `IndexOutOfRangeException`).
    #[must_use]
    pub fn is_syncpoint_expired(&self, id: u32, threshold: u32) -> bool {
        self.min_compare(
            id,
            self.counter_min[id as usize].load(Ordering::SeqCst),
            self.counter_max[id as usize].load(Ordering::SeqCst),
            as_i32(threshold),
        )
    }

    /// The wrap-aware expiry comparison, ported expression-for-expression from
    /// C# `MinCompare` (`NvHostSyncPt.cs:181-194`): with signed distances
    /// `min_diff = min - threshold` and `max_diff = max - threshold`
    /// (wrapping, as in C#'s unchecked context), a client-managed syncpoint is
    /// expired iff `min_diff >= 0`; otherwise iff
    /// `(max_diff as u32) >= (min_diff as u32)` -- i.e. `min` has reached the
    /// threshold, or the threshold lies outside the promised `(min, max]`
    /// window entirely.
    fn min_compare(&self, id: u32, min: i32, max: i32, threshold: i32) -> bool {
        let min_diff = min.wrapping_sub(threshold);
        let max_diff = max.wrapping_sub(threshold);

        if self.is_client_managed(id) {
            min_diff >= 0
        } else {
            as_u32(max_diff) >= as_u32(min_diff)
        }
    }
}

impl Default for NvHostSyncpt {
    fn default() -> Self {
        Self::new()
    }
}

/// Reinterpret a `u32` counter value as C#'s `int` (`(int)value`).
const fn as_i32(value: u32) -> i32 {
    i32::from_ne_bytes(value.to_ne_bytes())
}

/// Reinterpret an `i32` counter value as C#'s `uint` (`(uint)value`).
const fn as_u32(value: i32) -> u32 {
    u32::from_ne_bytes(value.to_ne_bytes())
}

#[cfg(test)]
mod tests {
    use super::{MAX_SYNCPOINTS, NvHostSyncpt, VBLANK0_SYNCPOINT_ID, VBLANK1_SYNCPOINT_ID, as_i32};
    use crate::services::syncpoints::{GpuSyncpoints, LocalSyncpoints};

    /// One `MinCompare` truth-table row: `(name, min, max, threshold, expired)`
    /// with values as the guest sees them (`u32`).
    type MinCompareCase = (&'static str, u32, u32, u32, bool);

    /// Run `MinCompare` rows against a syncpoint with the given management
    /// mode. Expected values follow C# `NvHostSyncPt.cs:181-194` exactly:
    /// `minDiff = (int)(min - threshold)`, `maxDiff = (int)(max - threshold)`;
    /// client-managed => `minDiff >= 0`; else `(uint)maxDiff >= (uint)minDiff`.
    fn check_min_compare(client_managed: bool, cases: &[MinCompareCase]) {
        let sp = NvHostSyncpt::new();
        let id = sp.allocate_syncpoint(client_managed);
        for &(name, min, max, threshold, expired) in cases {
            assert_eq!(
                sp.min_compare(id, as_i32(min), as_i32(max), as_i32(threshold)),
                expired,
                "{name}"
            );
        }
    }

    #[test]
    fn min_compare_truth_table() {
        check_min_compare(
            false,
            &[
                ("fresh syncpoint, threshold 0 is expired", 0, 0, 0, true),
                ("min at threshold is expired", 1, 5, 1, true),
                ("min past threshold is expired", 3, 3, 2, true),
                (
                    "min behind threshold with work promised is pending",
                    0,
                    5,
                    1,
                    false,
                ),
                (
                    "threshold beyond max (never promised) counts as expired",
                    5,
                    5,
                    6,
                    true,
                ),
                (
                    "wrap: pre-wrap min, post-wrap threshold inside window is pending",
                    0xFFFF_FFFE,
                    3,
                    2,
                    false,
                ),
                (
                    "wrap: min one below wrap, post-wrap threshold is pending",
                    0xFFFF_FFFF,
                    3,
                    2,
                    false,
                ),
                (
                    "wrap: min caught up to post-wrap threshold is expired",
                    2,
                    3,
                    2,
                    true,
                ),
                (
                    "threshold equal to min == max at the wrap edge is expired",
                    0xFFFF_FFFF,
                    0xFFFF_FFFF,
                    0xFFFF_FFFF,
                    true,
                ),
            ],
        );
    }

    #[test]
    fn min_compare_truth_table_client_managed() {
        check_min_compare(
            true,
            &[
                ("min past threshold is expired (max ignored)", 5, 0, 3, true),
                ("min at threshold is expired", 3, 100, 3, true),
                (
                    "min behind threshold is pending (max ignored)",
                    2,
                    100,
                    3,
                    false,
                ),
                (
                    "signed distance makes a far-ahead min pending",
                    0x8000_0000,
                    0x8000_0000,
                    0,
                    false,
                ),
            ],
        );
    }

    #[test]
    fn is_syncpoint_expired_tracks_stored_counters() {
        let sp = NvHostSyncpt::new();
        let id = sp.allocate_syncpoint(false);

        assert!(
            sp.is_syncpoint_expired(id, 0),
            "fresh: min == max == threshold"
        );
        assert_eq!(sp.increment_syncpoint_max_ext(id, 2), 2);
        assert!(
            !sp.is_syncpoint_expired(id, 2),
            "max promises 2 but min is still 0"
        );
        assert_eq!(sp.update_min(id, 2), 2);
        assert!(sp.is_syncpoint_expired(id, 2), "min caught up");
    }

    #[test]
    fn vblank_syncpoints_reserved_at_construction() {
        let sp = NvHostSyncpt::new();
        assert!(sp.is_syncpoint_allocated(VBLANK0_SYNCPOINT_ID));
        assert!(sp.is_syncpoint_allocated(VBLANK1_SYNCPOINT_ID));
        assert!(sp.is_client_managed(VBLANK0_SYNCPOINT_ID));
        assert!(sp.is_client_managed(VBLANK1_SYNCPOINT_ID));
        assert!(!sp.is_syncpoint_allocated(0), "0 is the invalid sentinel");
        assert!(!sp.is_syncpoint_allocated(1));
        assert!(
            !sp.is_syncpoint_allocated(u32::try_from(MAX_SYNCPOINTS).expect("fits")),
            "out of range is never allocated"
        );
    }

    #[test]
    fn allocator_starts_at_one_and_skips_vblanks() {
        let sp = NvHostSyncpt::new();
        for expected in 1..=25 {
            assert_eq!(sp.allocate_syncpoint(false), expected);
        }
        assert_eq!(
            sp.allocate_syncpoint(false),
            28,
            "26/27 are reserved for VBlank"
        );
    }

    #[test]
    fn exhaustion_returns_zero() {
        let sp = NvHostSyncpt::new();
        let mut allocated = Vec::new();
        loop {
            let id = sp.allocate_syncpoint(false);
            if id == 0 {
                break;
            }
            allocated.push(id);
        }
        // 192 ids minus the 0 sentinel and the two VBlank reservations.
        assert_eq!(allocated.len(), MAX_SYNCPOINTS - 3);
        assert!(!allocated.contains(&VBLANK0_SYNCPOINT_ID));
        assert!(!allocated.contains(&VBLANK1_SYNCPOINT_ID));
        let mut deduped = allocated.clone();
        deduped.sort_unstable();
        deduped.dedup();
        assert_eq!(deduped.len(), allocated.len(), "no id handed out twice");
        assert_eq!(sp.allocate_syncpoint(true), 0, "still exhausted");
    }

    #[test]
    fn release_then_reallocate_reuses_the_lowest_slot() {
        let sp = NvHostSyncpt::new();
        assert_eq!(sp.allocate_syncpoint(false), 1);
        assert_eq!(sp.allocate_syncpoint(false), 2);
        assert_eq!(sp.allocate_syncpoint(false), 3);

        sp.release_syncpoint(2, 0);
        assert!(!sp.is_syncpoint_allocated(2));
        assert_eq!(
            sp.allocate_syncpoint(false),
            2,
            "scan reuses the freed slot"
        );
    }

    #[test]
    fn release_snaps_counters_to_the_gpu_value() {
        let sp = NvHostSyncpt::new();
        let id = sp.allocate_syncpoint(false);
        assert_eq!(sp.increment_syncpoint_max_ext(id, 3), 3);

        sp.release_syncpoint(id, 7);
        assert_eq!(sp.read_syncpoint_min_value(id), 7);
        assert_eq!(
            sp.read_syncpoint_max_value(id),
            7,
            "max snapped to the GPU value"
        );
    }

    #[test]
    fn release_clears_the_client_managed_flag() {
        let sp = NvHostSyncpt::new();
        let id = sp.allocate_syncpoint(true);
        // Client-managed with min == 0: threshold 1 gives minDiff -1 => pending.
        assert!(!sp.is_syncpoint_expired(id, 1));

        sp.release_syncpoint(id, 0);
        assert_eq!(sp.allocate_syncpoint(false), id);
        // Same counters, non-client-managed: maxDiff == minDiff => expired.
        assert!(sp.is_syncpoint_expired(id, 1));
    }

    #[test]
    fn release_of_id_zero_is_a_noop() {
        let sp = NvHostSyncpt::new();
        sp.release_syncpoint(0, 123);
        assert!(!sp.is_syncpoint_allocated(0));
        assert_eq!(sp.read_syncpoint_min_value(0), 0, "counters untouched");
    }

    #[test]
    #[should_panic(expected = "not assigned")]
    fn release_of_an_unassigned_syncpoint_panics() {
        // C# throws ArgumentOutOfRangeException here.
        NvHostSyncpt::new().release_syncpoint(5, 0);
    }

    #[test]
    fn increment_syncpoint_max_ext_arithmetic() {
        let sp = NvHostSyncpt::new();
        let id = sp.allocate_syncpoint(false);

        assert_eq!(
            sp.increment_syncpoint_max_ext(id, 0),
            0,
            "count 0 reads max"
        );
        assert_eq!(sp.increment_syncpoint_max_ext(id, 3), 3);
        assert_eq!(sp.read_syncpoint_max_value(id), 3);
        assert_eq!(sp.increment_syncpoint_max_ext(id, 2), 5);
        assert_eq!(
            sp.increment_syncpoint_max_ext(id, 0),
            5,
            "count 0 leaves max alone"
        );

        // C# quirk mirrored exactly: a negative count skips the loop and
        // returns the initial result of 0, leaving the counter untouched.
        assert_eq!(sp.increment_syncpoint_max_ext(id, -1), 0);
        assert_eq!(sp.read_syncpoint_max_value(id), 5);
    }

    #[test]
    fn increment_syncpoint_max_adds_and_wraps() {
        let sp = NvHostSyncpt::new();
        let id = sp.allocate_syncpoint(false);

        assert_eq!(sp.increment_syncpoint_max(id, 10), 10);
        // Interlocked.Add of (int)u32::MAX is a wrapping -1: 10 - 1 = 9.
        assert_eq!(sp.increment_syncpoint_max(id, u32::MAX), 9);
        assert_eq!(sp.read_syncpoint_max_value(id), 9);
    }

    #[test]
    fn increment_syncpoint_min_and_update_min() {
        let sp = NvHostSyncpt::new();
        let id = sp.allocate_syncpoint(false);

        sp.increment_syncpoint_min(id);
        sp.increment_syncpoint_min(id);
        assert_eq!(sp.read_syncpoint_min_value(id), 2);

        assert_eq!(sp.update_min(id, 41), 41);
        assert_eq!(sp.read_syncpoint_min_value(id), 41);

        // Interlocked.Increment wraps at the u32 boundary.
        assert_eq!(sp.update_min(id, u32::MAX), u32::MAX);
        sp.increment_syncpoint_min(id);
        assert_eq!(sp.read_syncpoint_min_value(id), 0);
    }

    #[test]
    fn set_syncpoint_min_equal_syncpoint_max_stores_both() {
        let sp = NvHostSyncpt::new();
        let id = sp.allocate_syncpoint(false);
        assert_eq!(sp.increment_syncpoint_max_ext(id, 5), 5);

        sp.set_syncpoint_min_equal_syncpoint_max(id, 42);
        assert_eq!(sp.read_syncpoint_min_value(id), 42);
        assert_eq!(sp.read_syncpoint_max_value(id), 42);
    }

    #[test]
    fn increment_bumps_max_only_when_client_managed() {
        let gpu = LocalSyncpoints::new();
        let sp = NvHostSyncpt::new();
        let managed = sp.allocate_syncpoint(true);
        let unmanaged = sp.allocate_syncpoint(false);

        sp.increment(managed, &gpu);
        assert_eq!(sp.read_syncpoint_max_value(managed), 1, "max bumped");
        assert_eq!(
            gpu.read(managed as usize),
            Some(1),
            "GPU counter incremented"
        );

        sp.increment(unmanaged, &gpu);
        assert_eq!(sp.read_syncpoint_max_value(unmanaged), 0, "max untouched");
        assert_eq!(
            gpu.read(unmanaged as usize),
            Some(1),
            "GPU counter incremented"
        );
    }
}
