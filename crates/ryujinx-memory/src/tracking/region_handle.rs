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

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::{Condvar, Mutex, RwLock};

use super::InlinePending;
use super::MemoryTrackingInner;
use super::ReprotectBatch;
use super::concurrent_bitmap::{BitmapWatcher, ConcurrentBitmap};
use super::flags::RegionFlags;
use super::flush_batched_reprotects;
use super::multi_region_handle::ParentPreActionTracking;
use super::signals::{PreciseRegionSignal, RegionSignal};
use super::virtual_region::VirtualRegion;
use crate::enums::MemoryPermission;

/// Check count threshold to consider a handle "infrequently dirtied".
///
/// Tuned from C#'s `RegionHandle.CheckCountForInfrequent` (`3`) up to `256` for
/// non-BDA streaming buffers so multi-buffered ring pages stay volatile without
/// thrashing `mprotect`.
pub(super) const CHECK_COUNT_FOR_INFREQUENT: i32 = 256;

/// [`CHECK_COUNT_FOR_INFREQUENT`] for owners that report frames, where all clean
/// checks of a frame count as one.
///
/// Non-BDA streaming UBO/VB/IB/SSBO rings often span bursts separated by 30–240
/// frames; keeping pages volatile for `240` quiet frames eliminates per-burst
/// reprotect storms without affecting BDA handles (which use
/// [`BDA_INFREQUENT_FRAMES`]).
pub(super) const CHECK_FRAMES_FOR_INFREQUENT: i32 = 240;

/// [`CHECK_COUNT_FOR_INFREQUENT`] for handles that count every clean check even though
/// their owner reports frames, see [`RegionHandle::set_count_by_checks`].
///
/// Each further check of a page that became volatile has to compare its content, which
/// costs more than a write fault at some point. That takes a while, though: a fault
/// comes with two reprotects.
pub(super) const BDA_CHECK_COUNT_FOR_INFREQUENT: i32 = 64;

/// Most frames from one write to the next for a handle that counts every clean check to
/// be frequently written, no matter how many of those there were in between.
///
/// Covers pages that are written in every frame, or in every other one.
const RECENT_WRITE_FRAMES: u32 = 2;

/// Presented frames since the last write from which on a `count_by_checks`
/// handle counts as infrequent even with fewer than
/// [`BDA_CHECK_COUNT_FOR_INFREQUENT`] clean checks in between.
const BDA_INFREQUENT_FRAMES: u32 = 6;

/// `volatile_count` from which on the guest is known to write to a page: the owner
/// consuming the state that a new handle starts out with only makes for one.
const WRITTEN_AGAIN_COUNT: i32 = 2;

/// Consecutive dirty/consume cycles to make a handle volatile, unless its owner asks
/// for another number with [`RegionHandle::set_volatile_threshold`].
///
/// Tuned from C#'s `5` down to `3` (initial born-dirty consume + 2 consecutive
/// dirty GPU sequence ticks) so streaming ring buffers promote to volatile
/// mode in half the write-fault warm-up cycles while one-shot static uploads
/// (`volatile_count == 2`) remain write-tracked.
const VOLATILE_THRESHOLD: u8 = 3;

/// Shared (clonable) form of a region signal callback.
///
/// C# delegates are reference types that can be handed to several handles at
/// once (`SmartMultiRegionHandle.SplitHandle`, `MultiRegionHandle`
/// inheritance); the Rust port stores the boxed [`RegionSignal`] behind an
/// `Arc` for the same reason.
pub type SharedRegionSignal = Arc<dyn Fn(u64, u64) + Send + Sync>;

/// Shared (clonable) form of a precise region signal callback.
pub type SharedPreciseRegionSignal = Arc<dyn Fn(u64, u64, bool) -> bool + Send + Sync>;

/// Shared predicate deciding whether a host access to exactly `(address, size)`
/// has to run the armed `pre_action` first.
///
/// Host accesses are signalled in software with their exact extent and go
/// through the unprotected backing alias, so one that misses every byte the
/// `pre_action` guards may leave it armed instead of flushing the whole page.
pub type SharedHostFlushFilter = Arc<dyn Fn(u64, u64) -> bool + Send + Sync>;

/// Decision returned by a [`SubPageHandler`] for a single faulting guest
/// instruction on a `MemoryPermission::NONE` page.
///
/// Determines whether the access can be served directly through the
/// unprotected backing alias without lifting page protection or stalling on
/// GPU readbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubPageDecision {
    /// Uncompleted GPU data exists elsewhere on the guarded region, and this
    /// read does not overlap any GPU-modified bytes.
    AllowDisjointRead,
    /// Uncompleted GPU data exists elsewhere on the guarded region, and this
    /// write does not overlap any GPU-modified bytes.
    AllowDisjointWrite,
    /// Accessed bytes hit completed GPU-modified range(s) that can be drained
    /// without lifting `MemoryPermission::NONE`.
    ///
    /// Uncompleted GPU data exists elsewhere on the guarded region while the
    /// accessed range already completed (or has an earlier sync than a sibling
    /// range on the same page), so [`SubPageHandler::drain_hit_read_unlocked`]
    /// can drain it directly.
    AllowCompletedReadDrain,
    /// Uncompleted GPU data exists on the guarded region, and this write
    /// completely overwrites GPU-modified bytes.
    ///
    /// Overwritten bytes must be cleared non-blockingly via
    /// [`SubPageHandler::try_clear_before_write`] before writing the new bytes
    /// to backing memory.
    AllowOverwriteHit,
    /// All GPU work guarded by this handle has already completed, and this
    /// access does not overlap any unflushed GPU bytes in this handle.
    AlreadyCompletedDisjoint,
    /// All GPU work guarded by this handle has already completed, and this
    /// access overlaps unflushed GPU bytes (must fall through to perform a
    /// wait-free readback and lift page protection).
    AlreadyCompletedHit,
    /// The access cannot be served via sub-page emulation and must fall through
    /// to normal page-fault tracking / external flush.
    MustFlush,
}

/// Outcome of [`super::MemoryTracking::try_emulate_subpage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubPageEmulateOutcome {
    /// Disjoint guest read served via the unprotected backing alias.
    EmulatedRead,
    /// Disjoint guest write served via the unprotected backing alias.
    EmulatedWrite,
    /// Overwriting guest write served via the unprotected backing alias after
    /// clearing the overwritten GPU-modified byte range non-blockingly.
    EmulatedWriteHit,
    /// All guarded GPU work on the page has already completed; caller should
    /// fall through to normal tracking for a zero-wait readback and protection lift.
    AlreadyCompleted,
    /// Emulation declined (hit GPU-written read, BDA write exposure, in-flight
    /// readback, texture handle, etc.); caller must fall through to normal tracking.
    MustFlush,
    /// Page had no armed `pre_action` (e.g. normal `PROT_READ` write fault or
    /// already lifted by a racing thread); caller should fall through cleanly.
    NotApplicable,
}

/// Per-handle sub-page fault emulation callbacks installed by owners whose
/// GPU-modified byte extents are tracked at sub-page granularity (buffers).
///
/// Handles without a registered `SubPageHandler` (such as textures) always fall
/// through to full-page tracking when armed.
pub trait SubPageHandler: Send + Sync {
    /// Probe whether a faulting access of `size` bytes at `address` can be
    /// emulated while this handle's `pre_action` is armed.
    ///
    /// Called under `MemoryTracking`'s `tracking_lock`; implementations MUST
    /// NOT acquire `tracking_lock` or block on GPU/in-flight waits.
    fn probe(&self, address: u64, size: u64, is_write: bool) -> SubPageDecision;

    /// Probe whether a guest write of `size` bytes at `address` overlaps any
    /// un-armed GPU-modified ranges on this handle.
    ///
    /// Called under `MemoryTracking`'s `tracking_lock`; implementations MUST
    /// NOT acquire `tracking_lock` or block on GPU/in-flight waits.
    fn probe_unarmed_write(&self, address: u64, size: u64) -> SubPageDecision;

    /// Non-blockingly remove `[address, address + size)` from this handle's
    /// GPU-modified ranges before the guest write lands in backing memory.
    ///
    /// Returns `false` (leaving state unmodified) if an in-flight write-back
    /// overlaps `[address, address + size)` or the owner was superseded.
    /// MUST NEVER block on in-flight write-backs (called under `tracking_lock`).
    fn try_clear_before_write(&self, address: u64, size: u64) -> bool;

    /// Drain GPU-modified bytes overlapping `[address, address + size)` into
    /// guest backing memory without lifting `MemoryPermission::NONE`.
    ///
    /// Called after `MemoryTracking::try_emulate_subpage` drops `tracking_lock`.
    /// Returns `true` when `[address, address + size)` is clean in guest backing
    /// so `try_emulate_subpage` can re-probe and serve the read; `false` to fall
    /// back to full-page tracking.
    fn drain_hit_read_unlocked(&self, _address: u64, _size: u64) -> bool {
        false
    }

    /// Mark `[address, address + size)` dirty for future GPU upload and
    /// invalidate cached volatile page hashes after the emulated guest write
    /// has landed in backing memory.
    ///
    /// Returns `true` if the handler absorbed the exact `[address, address + size)`
    /// dirty range inline without needing whole-page `complete_write_signal(true)`
    /// (avoiding whole-page dirty re-uploads on BDA-exposed buffers).
    ///
    /// Called under `MemoryTracking`'s `tracking_lock`; MUST NOT block on
    /// in-flight write-backs.
    fn mark_after_write(&self, address: u64, size: u64) -> bool;
}

/// A `pre_action` work item prepared under `tracking_lock` and run outside it.
///
/// Running (or awaiting) the action outside `tracking_lock` ensures blocking
/// GPU readbacks never stall `GPU.MainThread`.
pub struct UnlockedPreAction {
    handle: Arc<RegionHandleState>,
    action: Option<(SharedRegionSignal, u64, u64)>,
}

impl UnlockedPreAction {
    /// Execute the popped `pre_action` or await the thread already running it.
    ///
    /// Uses panic-safe in-flight completion and returns the owning handle so
    /// callers can guarantee forward progress on guest page faults.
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

/// Armed state of a [`RegionHandleState`]'s `pre_action` callback.
#[derive(Default)]
enum ArmedPreAction {
    /// No `pre_action` is currently armed.
    #[default]
    None,
    /// Armed with the owning [`super::MultiRegionHandle`]'s shared callback
    /// (`ParentPreActionTracking::shared_action`), avoiding per-page
    /// `Arc::clone` / `Arc::drop` atomic RMWs during bulk arm/disarm passes.
    ParentShared,
    /// Armed with a per-handle / standalone [`SharedRegionSignal`].
    Custom(SharedRegionSignal),
}

/// Armed `pre_action` callback paired with optional parent tracking bundle:
/// - `parent`: shared [`ParentPreActionTracking`] holding `fault_ring`,
///   `lift_disarm_gen`, `disarm_start_seq`, `armed_words`, and `shared_action`.
/// - `parent_bit_idx`: this handle's page index inside `parent.armed_words`
///   and `parent.fault_ring`.
#[derive(Default)]
struct PreActionSlot {
    action: ArmedPreAction,
    parent: Option<Arc<ParentPreActionTracking>>,
    parent_bit_idx: usize,
}

impl PreActionSlot {
    #[inline]
    const fn is_armed(&self) -> bool {
        !matches!(self.action, ArmedPreAction::None)
    }

    #[inline]
    fn set_parent_armed(&self, armed: bool) {
        if let Some(ref parent) = self.parent {
            let mask = 1u64 << (self.parent_bit_idx & 63);
            if armed {
                parent.armed_words[self.parent_bit_idx >> 6].fetch_or(mask, Ordering::SeqCst);
            } else {
                parent.armed_words[self.parent_bit_idx >> 6].fetch_and(!mask, Ordering::SeqCst);
            }
        }
    }
}

/// Immutable initial [`VirtualRegion`]s populated once in
/// [`RegionHandle::with_regions`]. Granular 4 KiB handles cover exactly 2 regions
/// (1 host + 1 guest) and store them inline with zero heap allocation or mutex
/// acquisition on the hot arm/reprotect walk.
enum InitialRegions {
    Inline([Arc<VirtualRegion>; 2]),
    Heap(Box<[Arc<VirtualRegion>]>),
}

impl InitialRegions {
    fn from_vec(regions: Vec<Arc<VirtualRegion>>) -> Self {
        match <[Arc<VirtualRegion>; 2]>::try_from(regions) {
            Ok(arr) => Self::Inline(arr),
            Err(vec) => Self::Heap(vec.into_boxed_slice()),
        }
    }

    /// [`Self::from_vec`] of the `host` regions followed by the `guest` regions,
    /// without a heap allocation if there is just one of each.
    fn from_slices(host: &[Arc<VirtualRegion>], guest: &[Arc<VirtualRegion>]) -> Self {
        if let ([host], [guest]) = (host, guest) {
            Self::Inline([Arc::clone(host), Arc::clone(guest)])
        } else {
            Self::from_vec([host, guest].concat())
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Arc<VirtualRegion>] {
        match self {
            Self::Inline(arr) => arr.as_slice(),
            Self::Heap(boxed) => boxed,
        }
    }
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
    /// Clean checks since the last consumed write, or frames with at least one of
    /// them if the owner reports frames, unless `count_by_checks`.
    check_count: AtomicI32,
    /// Whether all clean checks count in spite of the owner reporting frames (see
    /// [`RegionHandle::set_count_by_checks`]).
    count_by_checks: AtomicBool,
    /// Last frame that `check_count` accounts for. Unused without frames.
    clean_frame: AtomicU32,
    /// Frame that the last write was consumed in, or `0` if there was none, or the owner
    /// does not report frames.
    last_dirty_frame: AtomicU32,
    volatile_count: AtomicI32,
    /// `volatile_count` from which on the handle is volatile. Never zero.
    volatile_threshold: AtomicU8,
    is_volatile: AtomicBool,
    /// Whether the owner checks this handle for volatility.
    ///
    /// Writes to a volatile page no longer fault, so they raise neither the
    /// dirty event nor the parent's dirty flag. Owners that wait for one of
    /// those (textures, descriptor pools) would miss them, so their handles
    /// must stay write-tracked.
    volatility_checked: AtomicBool,
    /// Whether the owner has to know about every single write, so that this must not
    /// become volatile (see [`RegionHandle::set_write_tracked_only`]).
    write_tracked_only: AtomicBool,
    /// Whether this may become dirty without a write (see
    /// [`RegionHandle::set_dirty_ahead`]).
    dirty_ahead: AtomicBool,
    /// Shared `dirty_ahead` flag owned by the parent [`super::MultiRegionHandle`],
    /// allowing [`super::MultiRegionHandle::set_dirty_ahead`] to toggle all child
    /// pages in O(1) without walking every 4 KiB handle under `tracking_lock`.
    parent_dirty_ahead: OnceLock<Arc<AtomicBool>>,
    /// Set when this handle was inherited into a second multi-region owner and
    /// therefore must read its local [`Self::dirty_ahead`] atomic instead of
    /// [`Self::parent_dirty_ahead`].
    use_local_dirty_ahead: AtomicBool,
    /// Shared flag owned by the parent [`super::MultiRegionHandle`] set to
    /// `true` if any child handle transitions to unmapped, enabling O(pages/64)
    /// bitmap arm-ahead scanning when all child handles remain mapped.
    ///
    /// Stored behind a `Mutex<Option<...>>` so handles inherited into a merged
    /// [`super::MultiRegionHandle`] cleanly rebind to the new parent's flag
    /// instead of poisoning `any_unmapped = true`.
    parent_any_unmapped: Mutex<Option<Arc<AtomicBool>>>,

    // Actions
    pre_action: Mutex<PreActionSlot>,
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
    /// Lock-free fast slot for the first `precise_action` registered on this
    /// handle, avoiding `Mutex` lock + `Arc::clone`/`Arc::drop` on hot host
    /// precise writes (e.g. GPU counter writebacks).
    precise_action_fast: OnceLock<SharedPreciseRegionSignal>,
    /// Set if `precise_action` is overwritten after initial registration,
    /// routing callers to `precise_action` behind the mutex.
    precise_action_overridden: AtomicBool,
    precise_action: Mutex<Option<SharedPreciseRegionSignal>>,
    /// Optional exact-extent predicate for host accesses (see
    /// [`SharedHostFlushFilter`]).
    host_flush_filter: OnceLock<SharedHostFlushFilter>,
    /// Optional sub-page fault emulation handler (buffers only; textures leave
    /// this `None`). Stored in a `Mutex` so inherited handles cleanly rebind to
    /// their new merged `Buffer` owner.
    subpage_handler: Mutex<Option<Arc<dyn SubPageHandler>>>,
    /// Lock-free mirror of `subpage_handler.is_some()`.
    has_subpage_handler: AtomicBool,

    /// Actions fired when the dirty flag transitions to set.
    /// Mirrors the C# `OnDirty` event (`RegisterDirtyEvent`).
    on_dirty: Mutex<Vec<Arc<dyn Fn() + Send + Sync>>>,
    /// Lock-free mirror of `!on_dirty.is_empty()` for the hot fault fast path.
    has_on_dirty: AtomicBool,

    /// Lock-free parent dirty flag used by [`super::MultiRegionHandle`] and
    /// [`super::SmartMultiRegionHandle`] so hot guest write faults avoid
    /// locking `parent_signal` or cloning an `Arc<dyn Fn()>`.
    parent_dirty_flag: OnceLock<Arc<AtomicBool>>,
    /// Set when a custom closure was installed via
    /// [`RegionHandle::set_parent_dirty_signal`].
    has_custom_parent_signal: AtomicBool,
    /// Parent multi-region handle write notification.
    /// Mirrors C# `Parent?.SignalWrite()` (invoked on every write signal).
    parent_signal: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,

    /// Immutable initial virtual regions populated once in [`RegionHandle::with_regions`].
    /// Read lock-free on every arm/reprotect walk without taking a per-page mutex.
    initial_regions: InitialRegions,
    /// Overflow regions added after construction by [`VirtualRegion::split`]
    /// (only possible for multi-page handles; always empty for 4 KiB granular handles).
    split_regions: Mutex<Vec<Arc<VirtualRegion>>>,
    /// Lock-free mirror of `!split_regions.is_empty()`.
    has_split_regions: AtomicBool,
    /// Set to `true` once [`RegionHandle::unlink_deferred`] or [`RegionHandle::drop`]
    /// has unlinked this handle from every virtual region.
    unlinked: AtomicBool,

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

    /// Take (consume) the pre-action, keeping the `has_pre_action` mirror and
    /// parent armed bitmap in sync. Mirrors C# `Interlocked.Exchange(ref _preAction, null)`.
    fn take_pre_action(&self) -> Option<SharedRegionSignal> {
        let mut guard = self.pre_action.lock();
        let action = match std::mem::replace(&mut guard.action, ArmedPreAction::None) {
            ArmedPreAction::None => None,
            ArmedPreAction::ParentShared => guard
                .parent
                .as_ref()
                .and_then(|p| p.shared_action.get())
                .cloned(),
            ArmedPreAction::Custom(a) => Some(a),
        };
        if action.is_some() {
            self.has_pre_action.store(false, Ordering::Release);
            if let Some(ref parent) = guard.parent {
                parent.disarm_start_seq.fetch_add(1, Ordering::SeqCst);
                guard.set_parent_armed(false);
                parent.fault_ring.record_fault(guard.parent_bit_idx);
            }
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

    /// Whether any thread is currently executing a popped `pre_action` on this handle.
    #[inline]
    #[must_use]
    pub(crate) fn has_inflight_pre_action(&self) -> bool {
        self.pre_action_in_flight.load(Ordering::Acquire) != 0
    }

    /// Whether this handle is currently unmapped.
    #[inline]
    #[must_use]
    pub(crate) fn is_unmapped(&self) -> bool {
        self.unmapped.load(Ordering::Acquire)
    }

    /// Whether `[address, address + size)` overlaps this handle's real
    /// (unaligned) byte range.
    #[inline]
    #[must_use]
    pub(crate) const fn overlaps_real_range(&self, address: u64, size: u64) -> bool {
        let end = address.saturating_add(size);
        self.real_address < end && address < self.real_end_address()
    }

    /// Clone this handle's installed [`SubPageHandler`], if any.
    #[inline]
    #[must_use]
    pub(crate) fn subpage_handler(&self) -> Option<Arc<dyn SubPageHandler>> {
        if !self.has_subpage_handler.load(Ordering::Acquire) {
            return None;
        }
        self.subpage_handler.lock().clone()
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
        if guard.is_armed()
            && self.pre_action_in_flight.load(Ordering::Acquire) == 0
            && should_clear()
        {
            let old = std::mem::replace(&mut guard.action, ArmedPreAction::None);
            self.has_pre_action.store(false, Ordering::Release);
            if let Some(ref parent) = guard.parent {
                parent.disarm_start_seq.fetch_add(1, Ordering::SeqCst);
                guard.set_parent_armed(false);
                parent.lift_disarm_gen.fetch_add(1, Ordering::SeqCst);
            }
            drop(guard);
            drop(old);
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
            let mut pending = InlinePending::<8>::new();
            let _lock = self.tracking.tracking_lock.lock();
            self.for_each_region(|region| {
                pending.add(region.update_protection_deferred());
            });
            pending.flush(&self.tracking);
        }
        cleared
    }

    /// Invokes the installed `precise_action` (lock-free via
    /// `precise_action_fast` when never overwritten, falling back to
    /// `precise_action` mutex otherwise).
    #[inline]
    fn invoke_precise_action(&self, address: u64, size: u64, write: bool) -> bool {
        if !self.precise_action_overridden.load(Ordering::Acquire) {
            return self
                .precise_action_fast
                .get()
                .is_some_and(|action| action(address, size, write));
        }
        let action = self.precise_action.lock().clone();
        action.is_some_and(|action| action(address, size, write))
    }

    /// Runs `precise_action` if present (under `tracking_lock`), returning
    /// `true` if the precise action handled the access and regular signaling
    /// should be skipped.
    pub fn try_signal_precise_only(&self, address: u64, size: u64, write: bool) -> bool {
        !self.unmapped.load(Ordering::Acquire) && self.invoke_precise_action(address, size, write)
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

    /// Whether any `on_dirty` callbacks are registered on this handle.
    #[inline]
    #[must_use]
    pub(crate) fn has_on_dirty(&self) -> bool {
        self.has_on_dirty.load(Ordering::Acquire)
    }

    /// Whether a custom `parent_signal` closure is installed on this handle.
    #[inline]
    #[must_use]
    pub(crate) fn has_custom_parent_signal(&self) -> bool {
        self.has_custom_parent_signal.load(Ordering::Acquire)
    }

    /// Notify the owning multi-region handle that a write occurred.
    #[inline]
    fn notify_parent_dirty(&self) {
        if self.has_custom_parent_signal.load(Ordering::Acquire) {
            let parent = self.parent_signal.lock().clone();
            if let Some(parent) = parent {
                parent();
            }
        } else if let Some(flag) = self.parent_dirty_flag.get() {
            flag.store(true, Ordering::Release);
        }
    }

    /// Lock-free-callback fast path for a write signal when the caller has
    /// already verified no `pre_action`, `on_dirty`, or custom `parent_signal`
    /// is installed on this handle.
    #[inline]
    pub(crate) fn signal_write_fast(&self) {
        if self.unmapped.load(Ordering::Acquire) {
            return;
        }
        self.set_dirty(true);
        if let Some(flag) = self.parent_dirty_flag.get() {
            flag.store(true, Ordering::Release);
        }
    }

    /// Applies the write-dirtying half of [`Self::signal`] after any unlocked
    /// `pre_action` has finished.
    pub fn complete_write_signal(&self, write: bool) {
        if self.unmapped.load(Ordering::Acquire) || !write {
            return;
        }
        let old_dirty = self.dirty();
        self.set_dirty(true);
        if !old_dirty && self.has_on_dirty.load(Ordering::Acquire) {
            let callbacks = self.on_dirty.lock().clone();
            for callback in &callbacks {
                callback();
            }
        }
        self.notify_parent_dirty();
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
            if !old_dirty && self.has_on_dirty.load(Ordering::Acquire) {
                // Mirrors C# `OnDirty?.Invoke()`. Snapshot so callbacks run
                // without holding the list lock.
                let callbacks = self.on_dirty.lock().clone();
                for callback in &callbacks {
                    callback();
                }
            }

            // Mirrors C# `Parent?.SignalWrite()` (on every write).
            self.notify_parent_dirty();
        }
    }

    /// Signal a precise memory access. Returns `true` if a precise action was
    /// performed and returned `true`.
    ///
    /// Mirrors C# `RegionHandle.SignalPrecise`.
    pub fn signal_precise(&self, address: u64, size: u64, write: bool) -> bool {
        if !self.unmapped.load(Ordering::Acquire)
            && self.invoke_precise_action(address, size, write)
        {
            return true;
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
                if let Some(flag) = self.parent_any_unmapped.lock().as_ref() {
                    flag.store(true, Ordering::Release);
                }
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
        self.split_regions.lock().push(region);
        self.has_split_regions.store(true, Ordering::Release);
    }

    /// Visits every [`VirtualRegion`] currently covering this handle without
    /// acquiring any mutex on unsplit handles (including all 4 KiB granular handles).
    #[inline]
    fn for_each_region(&self, mut f: impl FnMut(&Arc<VirtualRegion>)) {
        if self.unlinked.load(Ordering::Acquire) {
            return;
        }
        for region in self.initial_regions.as_slice() {
            f(region);
        }
        if self.has_split_regions.load(Ordering::Acquire) {
            for region in self.split_regions.lock().iter() {
                f(region);
            }
        }
    }

    /// Returns `true` when `pred` holds for every [`VirtualRegion`] covering
    /// this handle, lock-free on unsplit handles.
    #[inline]
    fn all_regions(&self, mut pred: impl FnMut(&Arc<VirtualRegion>) -> bool) -> bool {
        if self.unlinked.load(Ordering::Acquire) {
            return true;
        }
        if !self.initial_regions.as_slice().iter().all(&mut pred) {
            return false;
        }
        if self.has_split_regions.load(Ordering::Acquire) {
            return self.split_regions.lock().iter().all(pred);
        }
        true
    }

    /// Returns `true` when `pred` holds for any [`VirtualRegion`] covering
    /// this handle, lock-free on unsplit handles.
    #[inline]
    fn any_region(&self, mut pred: impl FnMut(&Arc<VirtualRegion>) -> bool) -> bool {
        if self.unlinked.load(Ordering::Acquire) {
            return false;
        }
        if self.initial_regions.as_slice().iter().any(&mut pred) {
            return true;
        }
        if self.has_split_regions.load(Ordering::Acquire) {
            return self.split_regions.lock().iter().any(pred);
        }
        false
    }

    /// `volatile_count` from which on this handle is volatile.
    #[inline]
    fn volatile_threshold(&self) -> i32 {
        i32::from(self.volatile_threshold.load(Ordering::Relaxed))
    }

    /// Clear the volatile state of this handle.
    ///
    /// Mirrors C# `RegionHandle.ClearVolatile`.
    fn clear_volatile(&self) {
        self.volatile_count.store(0, Ordering::Relaxed);
        self.is_volatile.store(false, Ordering::Release);
    }

    /// Return a volatile handle to write tracking: consume its latched dirty
    /// flag and record the deferred protection updates that make its next write
    /// fault. Returns `false`, changing nothing, if the handle is not volatile,
    /// is unmapped, or guards GPU data with a `pre_action`.
    ///
    /// Writes that landed before the updates are applied raised no signal, so
    /// the caller has to look at the memory again afterwards. Caller MUST hold
    /// `self.tracking.tracking_lock`.
    fn clear_volatile_and_reprotect(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) -> bool {
        if !self.is_volatile.load(Ordering::Acquire)
            || self.unmapped.load(Ordering::Acquire)
            || self.has_pending_or_inflight_pre_action()
        {
            return false;
        }

        self.clear_volatile();
        // The page went unwritten for many checks, so its next write counts as
        // an infrequent one.
        self.restart_clean_checks(self.infrequent_threshold());
        self.last_dirty_frame.store(0, Ordering::Relaxed);
        self.set_dirty(false);
        self.update_regions_protection_deferred(pending);
        true
    }

    /// Install a shared `pre_action` without applying OS page protection
    /// updates yet. Returns `true` if no action was previously installed.
    ///
    /// Unlike C# `RegisterAction`, volatile handles stay volatile: the action
    /// takes precedence over their latched dirty flag in
    /// [`Self::required_permission`], so accesses still fault until it has run.
    /// The page is then writable at once, rather than having to become volatile
    /// again through as many more write faults.
    pub(crate) fn set_pre_action_shared_flag(&self, action: SharedRegionSignal) -> bool {
        let (last_was_none, old_action) = {
            let mut guard = self.pre_action.lock();
            let last_was_none = !guard.is_armed();
            let new_action = if guard
                .parent
                .as_ref()
                .and_then(|p| p.shared_action.get())
                .is_some_and(|shared| Arc::ptr_eq(shared, &action))
            {
                ArmedPreAction::ParentShared
            } else {
                ArmedPreAction::Custom(action)
            };
            let old_action = std::mem::replace(&mut guard.action, new_action);
            self.has_pre_action.store(true, Ordering::Release);
            if last_was_none {
                guard.set_parent_armed(true);
            }
            drop(guard);
            (last_was_none, old_action)
        };
        drop(old_action);
        last_was_none
    }

    /// Install a shared `pre_action` only when none is armed, without applying
    /// OS page protection updates yet. Returns `true` if it was installed.
    /// Keeps volatile handles volatile, see [`Self::set_pre_action_shared_flag`].
    ///
    /// The armed check runs under the `pre_action` lock so it serializes with
    /// both `take_pre_action` and `clear_pre_action_flag_if_idle`: a thread
    /// that consumes or clears the armed action afterwards observes every GPU
    /// modification recorded before this call.
    pub(crate) fn arm_pre_action_shared_flag(&self, action: &SharedRegionSignal) -> bool {
        let mut guard = self.pre_action.lock();
        if guard.is_armed() {
            drop(guard);
            return false;
        }
        guard.action = if guard
            .parent
            .as_ref()
            .and_then(|p| p.shared_action.get())
            .is_some_and(|shared| Arc::ptr_eq(shared, action))
        {
            ArmedPreAction::ParentShared
        } else {
            ArmedPreAction::Custom(Arc::clone(action))
        };
        self.has_pre_action.store(true, Ordering::Release);
        guard.set_parent_armed(true);
        drop(guard);
        true
    }

    /// Batched parent-shared variant of [`Self::arm_pre_action_shared_flag`]:
    /// arms `ArmedPreAction::ParentShared` with ZERO `Arc::clone` when this
    /// handle still belongs to `expected_parent`, deferring the `armed_words`
    /// bitmap `fetch_or` to the caller's per-word batch.
    ///
    /// Returns `(did_arm, defer_bitmap_bit)`.
    pub(crate) fn arm_pre_action_parent_shared_deferred_bitmap(
        &self,
        expected_parent: &Arc<ParentPreActionTracking>,
        action: &SharedRegionSignal,
    ) -> (bool, bool) {
        if self.has_pre_action.load(Ordering::Acquire) {
            return (false, false);
        }
        let mut guard = self.pre_action.lock();
        if guard.is_armed() {
            drop(guard);
            return (false, false);
        }
        if guard
            .parent
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, expected_parent))
        {
            guard.action = ArmedPreAction::ParentShared;
            self.has_pre_action.store(true, Ordering::Release);
            drop(guard);
            (true, true)
        } else {
            guard.action = ArmedPreAction::Custom(Arc::clone(action));
            self.has_pre_action.store(true, Ordering::Release);
            guard.set_parent_armed(true);
            drop(guard);
            (true, false)
        }
    }

    /// Batched custom-action variant of [`Self::arm_pre_action_shared_flag`]
    /// used when `action` differs from `expected_parent.shared_action`.
    ///
    /// Returns `(did_arm, defer_bitmap_bit)`.
    pub(crate) fn arm_pre_action_custom_deferred_bitmap(
        &self,
        expected_parent: &Arc<ParentPreActionTracking>,
        action: &SharedRegionSignal,
    ) -> (bool, bool) {
        if self.has_pre_action.load(Ordering::Acquire) {
            return (false, false);
        }
        let mut guard = self.pre_action.lock();
        if guard.is_armed() {
            drop(guard);
            return (false, false);
        }
        let same_parent = guard
            .parent
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, expected_parent));
        guard.action = ArmedPreAction::Custom(Arc::clone(action));
        self.has_pre_action.store(true, Ordering::Release);
        if !same_parent {
            guard.set_parent_armed(true);
        }
        drop(guard);
        (true, same_parent)
    }

    /// Reconciles this handle's bit in `expected_parent.armed_words` under
    /// `self.pre_action.lock()` after a concurrent disarm raced with a batched
    /// per-word `armed_words.fetch_or`.
    pub(crate) fn reconcile_parent_armed_bit(
        &self,
        expected_parent: &Arc<ParentPreActionTracking>,
    ) {
        let guard = self.pre_action.lock();
        if guard
            .parent
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, expected_parent))
        {
            guard.set_parent_armed(guard.is_armed());
        }
        drop(guard);
    }

    /// Whether a query on a neighboring page may consume this handle's dirty
    /// state early.
    ///
    /// Volatile pages stay latched dirty, so there is nothing to consume. Consuming
    /// ahead advances the volatile count like the page's own query does, so every page
    /// that is not volatile yet qualifies.
    pub(crate) fn can_consume_ahead(&self) -> bool {
        self.dirty()
            && !self.unmapped.load(Ordering::Acquire)
            && !self.has_pending_or_inflight_pre_action()
            && !self.is_volatile.load(Ordering::Acquire)
            && self.volatile_count.load(Ordering::Relaxed) < self.volatile_threshold()
    }

    /// Consume the dirty flag ahead of this page's own query and record the
    /// deferred protection updates.
    ///
    /// Counts as a consecutive dirty check: the page's own query will find it
    /// clean, so pages that are always consumed ahead would otherwise never
    /// become volatile. Caller MUST hold `self.tracking.tracking_lock`.
    pub(crate) fn consume_ahead_deferred(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        self.reprotect_deferred(false, true, pending);
    }

    /// `check_count` from which on the next write counts as an infrequent one.
    #[inline]
    fn infrequent_threshold(&self) -> i32 {
        if self.count_by_checks.load(Ordering::Relaxed) {
            BDA_CHECK_COUNT_FOR_INFREQUENT
        } else if self.tracking.frame_number() == 0 {
            CHECK_COUNT_FOR_INFREQUENT
        } else {
            CHECK_FRAMES_FOR_INFREQUENT
        }
    }

    /// Whether the last write was consumed so few frames before `frame` that the next one
    /// counts as a frequent one regardless of the checks in between. There may be dozens
    /// of those in a frame if all of them count.
    #[inline]
    fn was_written_recently(&self, frame: u32) -> bool {
        let last_frame = self.last_dirty_frame.load(Ordering::Relaxed);
        frame != 0
            && last_frame != 0
            && self.count_by_checks.load(Ordering::Relaxed)
            && frame.wrapping_sub(last_frame) <= RECENT_WRITE_FRAMES
    }

    /// Whether the next write counts as an infrequent one.
    #[inline]
    fn is_infrequent(&self) -> bool {
        let frame = self.tracking.frame_number();
        if self.was_written_recently(frame) {
            return false;
        }
        if self.check_count.load(Ordering::Relaxed) >= self.infrequent_threshold() {
            return true;
        }
        let last_frame = self.last_dirty_frame.load(Ordering::Relaxed);
        frame != 0
            && last_frame != 0
            && self.count_by_checks.load(Ordering::Relaxed)
            && frame.wrapping_sub(last_frame) >= BDA_INFREQUENT_FRAMES
    }

    /// Whether this may be marked dirty along with the page in front of it, which the
    /// guest just wrote to and `other` belongs to: both are part of the same multi-region
    /// handle, and going by the last times, the guest is about to write to this one too.
    ///
    /// Caller MUST hold `self.tracking.tracking_lock`.
    pub(crate) fn can_dirty_ahead_with(&self, other: &Self) -> bool {
        let is_sibling = match (self.parent_dirty_flag.get(), other.parent_dirty_flag.get()) {
            (Some(parent), Some(other_parent)) => {
                self.id == other.id && Arc::ptr_eq(parent, other_parent)
            }
            _ => false,
        };
        let dirty_ahead = if self.use_local_dirty_ahead.load(Ordering::Acquire) {
            self.dirty_ahead.load(Ordering::Relaxed)
        } else {
            self.parent_dirty_ahead.get().map_or_else(
                || self.dirty_ahead.load(Ordering::Relaxed),
                |shared| shared.load(Ordering::Acquire),
            )
        };
        is_sibling
            && dirty_ahead
            && !self.write_tracked_only.load(Ordering::Relaxed)
            && !self.unmapped.load(Ordering::Acquire)
            && self.volatile_count.load(Ordering::Relaxed) >= WRITTEN_AGAIN_COUNT
            && !self.is_infrequent()
    }

    /// Whether every clean check counts, as opposed to one per frame.
    #[inline]
    fn counts_every_check(&self) -> bool {
        self.count_by_checks.load(Ordering::Relaxed) || self.tracking.frame_number() == 0
    }

    /// Change what is counted, see [`RegionHandle::set_count_by_checks`].
    fn set_count_by_checks(&self, by_checks: bool) {
        if self.count_by_checks.load(Ordering::Relaxed) == by_checks {
            return;
        }
        let is_infrequent = self.is_infrequent();
        self.count_by_checks.store(by_checks, Ordering::Relaxed);
        // Checks do not convert to frames, or the other way around. All that carries over
        // is whether there were enough of them.
        self.restart_clean_checks(if is_infrequent {
            self.infrequent_threshold()
        } else {
            0
        });
    }

    /// Continue counting clean checks from `check_count`, leaving out those that
    /// are still to come in the current frame, if it is frames that count.
    fn restart_clean_checks(&self, check_count: i32) {
        self.check_count.store(check_count, Ordering::Relaxed);
        self.clean_frame
            .store(self.tracking.frame_number(), Ordering::Relaxed);
    }

    /// Count a clean check, unless there was one in the same frame already (if it is
    /// frames that count), or enough of them for the next write to be an infrequent one.
    #[inline]
    fn count_clean_check(&self) {
        if self.check_count.load(Ordering::Relaxed) >= self.infrequent_threshold() {
            return;
        }
        let frame = self.tracking.frame_number();
        // Most checks are not the first one of their frame, and write nothing.
        if self.counts_every_check()
            || (self.clean_frame.load(Ordering::Relaxed) != frame
                && self.clean_frame.swap(frame, Ordering::Relaxed) != frame)
        {
            self.check_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record that the owner checks this handle for volatility (writes only
    /// the first time).
    #[inline]
    fn note_volatility_checked(&self) {
        if !self.volatility_checked.load(Ordering::Relaxed) {
            self.volatility_checked.store(true, Ordering::Relaxed);
        }
    }

    /// Collect deferred protection updates for all virtual regions covered by
    /// this handle. Caller MUST hold `self.tracking.tracking_lock`.
    pub(crate) fn update_regions_protection_deferred(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        self.for_each_region(|region| {
            if let Some(update) = region.update_protection_deferred() {
                pending.push(update);
            }
        });
    }

    /// Collect deferred protection updates right after arming a `pre_action` on
    /// this handle. Uses the lock-free `NONE`-absorbing fast path on each
    /// region while the handle remains mapped and armed (skipping per-region
    /// handle locks and already-`NONE` regions), falling back to full
    /// recomputation if a concurrent unmap or disarm raced before
    /// `tracking_lock` was acquired.
    ///
    /// Caller MUST hold `self.tracking.tracking_lock`.
    pub(crate) fn update_regions_protection_for_arm_deferred(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        self.for_each_arm_protection_update(|addr, size, perm, guest| {
            pending.push((addr, size, perm, guest));
        });
    }

    /// Invokes `emit(addr, size, perm, guest)` for each virtual region whose
    /// protection changes right after arming a `pre_action` on this handle.
    ///
    /// Caller MUST hold `self.tracking.tracking_lock`.
    pub(crate) fn for_each_arm_protection_update(
        &self,
        mut emit: impl FnMut(u64, u64, MemoryPermission, bool),
    ) {
        let demands_none =
            !self.unmapped.load(Ordering::Acquire) && self.has_pending_or_inflight_pre_action();
        self.for_each_region(|region| {
            let update = if demands_none {
                region.force_none_protection_deferred()
            } else {
                region.update_protection_deferred()
            };
            if let Some((addr, size, perm, guest)) = update {
                emit(addr, size, perm, guest);
            }
        });
    }

    /// Apply `NONE` (or fallback) protection updates for this single handle
    /// without heap allocation.
    fn apply_arm_protection_inline(&self) {
        let mut pending = InlinePending::<8>::new();
        let _lock = self.tracking.tracking_lock.lock();
        let demands_none =
            !self.unmapped.load(Ordering::Acquire) && self.has_pending_or_inflight_pre_action();
        self.for_each_region(|region| {
            let update = if demands_none {
                region.force_none_protection_deferred()
            } else {
                region.update_protection_deferred()
            };
            pending.add(update);
        });
        pending.flush(&self.tracking);
    }

    /// Register an action (already in shared form) to perform when the
    /// tracked region is read or written.
    ///
    /// Mirrors C# `RegionHandle.RegisterAction`: when this installs an action
    /// where none was present, all regions are reprotected (to
    /// `MemoryPermission::NONE`) so any access signals.
    pub fn register_action_shared(&self, action: SharedRegionSignal) {
        if self.set_pre_action_shared_flag(action) {
            self.apply_arm_protection_inline();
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
        if self.is_volatile.load(Ordering::Acquire) {
            return;
        }

        self.set_dirty(as_dirty);

        // Armed `pre_action` handles already require `NONE` (which supersedes
        // `READ`). When every region already carries `NONE`, skip locking each
        // region's handle list and emit zero redundant reprotect updates.
        if !as_dirty
            && self.has_pre_action.load(Ordering::Acquire)
            && !self.unmapped.load(Ordering::Acquire)
            && self.all_regions(|region| region.has_permission(MemoryPermission::NONE))
        {
            if self.tracking.frame_number() == 0 && self.check_count.load(Ordering::Relaxed) > 0 {
                self.check_count.fetch_sub(1, Ordering::Relaxed);
            }
            return;
        }

        let protection_changes = self.any_region(|region| region.is_protection_outdated());
        if !protection_changes {
            // Counteract the check count being incremented when this handle
            // was forced dirty. It doesn't count for protected write
            // tracking. Multi-page queries don't count dirty checks, so there
            // may be nothing to counteract. With frames, nobody counts them.
            if self.tracking.frame_number() == 0 && self.check_count.load(Ordering::Relaxed) > 0 {
                self.check_count.fetch_sub(1, Ordering::Relaxed);
            }
            return;
        }

        if !as_dirty {
            let frequent = !self.is_infrequent() && self.volatility_checked.load(Ordering::Relaxed);
            // Only now, as the above is about the write before this one.
            self.last_dirty_frame
                .store(self.tracking.frame_number(), Ordering::Relaxed);

            let volatile_count = if consecutive_check || frequent {
                self.volatile_count.fetch_add(1, Ordering::Relaxed) + 1
            } else {
                self.volatile_count.store(0, Ordering::Relaxed);
                0
            };

            if volatile_count >= self.volatile_threshold()
                && !self.has_pre_action.load(Ordering::Acquire)
                && !self.write_tracked_only.load(Ordering::Relaxed)
            {
                // Latch dirty=true BEFORE publishing `is_volatile = true`
                // with Release ordering so any reader observing volatility
                // also observes dirty=true in the shared `dirty_bitmap`.
                self.set_dirty(true);
                self.is_volatile.store(true, Ordering::Release);
                // The write that led here left the page writable, which it has to
                // be from now on. That usually leaves nothing to update.
                self.update_regions_protection_deferred(pending);
                return;
            }

            self.restart_clean_checks(0);
        }

        self.update_regions_protection_deferred(pending);
    }

    /// Consume the dirty flag and reprotect all covered regions.
    ///
    /// Mirrors C# `RegionHandle.Reprotect(bool asDirty, bool consecutiveCheck)`.
    pub fn reprotect(&self, as_dirty: bool, consecutive_check: bool) {
        if self.is_volatile.load(Ordering::Acquire) {
            return;
        }

        let mut pending = Vec::new();
        {
            let _lock = self.tracking.tracking_lock.lock();
            self.reprotect_deferred(as_dirty, consecutive_check, &mut pending);
            flush_batched_reprotects(&self.tracking, &mut pending);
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
    /// Mirrors the C# `RegionHandle` constructor without a shared bitmap,
    /// including its tail:
    /// `_regions = tracking.GetVirtualRegionsForHandle(...)`,
    /// `_guestRegions = GetGuestRegions(...)` and `InitializeRegions()`.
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

        let handle = Self::with_regions(
            tracking,
            address,
            size,
            real_address,
            real_size,
            bitmap,
            0,
            id,
            mapped,
            InitialRegions::from_vec(all_regions),
        );
        handle.recheck_mapped(mapped);
        handle
    }

    /// Create new region handles backed by a shared bitmap, registering all of
    /// them on the covered virtual regions in one pass.
    ///
    /// The handle at index `i` tracks the `real_size` bytes at
    /// `real_address + i * real_size` with bit `first_bit + i`, and `ranges[i]` is
    /// that range aligned to pages.
    ///
    /// Caller MUST hold `tracking_lock`.
    ///
    /// Mirrors a loop of the C# `RegionHandle` constructor taking a
    /// `ConcurrentBitmap` and bit index (used by `MultiRegionHandle`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_bulk(
        tracking: &Arc<MemoryTrackingInner>,
        ranges: &[(u64, u64)],
        real_address: u64,
        real_size: u64,
        bitmap: &Arc<ConcurrentBitmap>,
        first_bit: usize,
        id: i32,
        flags: RegionFlags,
    ) -> Vec<Self> {
        let memory_manager = &tracking.memory_manager;
        let total_size = ranges.len() as u64 * real_size;
        let real_address_of = |index: usize| real_address + index as u64 * real_size;

        // Almost always the whole range is mapped, which takes a single check.
        let all_mapped = memory_manager.is_range_mapped(real_address, total_size);
        let mapped: Vec<bool> = (0..ranges.len())
            .map(|i| all_mapped || memory_manager.is_range_mapped(real_address_of(i), real_size))
            .collect();
        // Mirrors C# `Dirty = mapped` in the bitmap-based constructor.
        for (i, &mapped) in mapped.iter().enumerate() {
            bitmap.set(first_bit + i, mapped);
        }

        let host_regions = tracking.get_virtual_regions_for_handles(ranges, false);
        let guest_regions = if flags.contains(RegionFlags::UNALIGNED_ACCESS) {
            let guest_ranges: Vec<(u64, u64)> = ranges
                .iter()
                .map(|&(address, size)| tracking.get_unaligned_safe_region(address, size))
                .collect();
            tracking.get_virtual_regions_for_handles(&guest_ranges, true)
        } else {
            tracking.get_virtual_regions_for_handles(ranges, true)
        };

        let handles: Vec<Self> = ranges
            .iter()
            .zip(&mapped)
            .enumerate()
            .map(|(i, (&(address, size), &mapped))| {
                Self::with_regions(
                    Arc::clone(tracking),
                    address,
                    size,
                    real_address_of(i),
                    real_size,
                    Arc::clone(bitmap),
                    first_bit + i,
                    id,
                    mapped,
                    InitialRegions::from_slices(
                        host_regions.covering(i),
                        guest_regions.covering(i),
                    ),
                )
            })
            .collect();

        // Nothing changed for any of them if all were mapped, and still are.
        if !all_mapped || !memory_manager.is_range_mapped(real_address, total_size) {
            for (handle, &mapped) in handles.iter().zip(&mapped) {
                handle.recheck_mapped(mapped);
            }
        }
        handles
    }

    /// Shared constructor body: builds the state and registers it on the
    /// covered virtual regions. Has to be followed by [`Self::recheck_mapped`].
    #[allow(clippy::too_many_arguments)]
    fn with_regions(
        tracking: Arc<MemoryTrackingInner>,
        address: u64,
        size: u64,
        real_address: u64,
        real_size: u64,
        bitmap: Arc<ConcurrentBitmap>,
        bit: usize,
        id: i32,
        mapped: bool,
        initial_regions: InitialRegions,
    ) -> Self {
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
            count_by_checks: AtomicBool::new(false),
            clean_frame: AtomicU32::new(0),
            last_dirty_frame: AtomicU32::new(0),
            volatile_count: AtomicI32::new(0),
            volatile_threshold: AtomicU8::new(VOLATILE_THRESHOLD),
            is_volatile: AtomicBool::new(false),
            volatility_checked: AtomicBool::new(false),
            write_tracked_only: AtomicBool::new(false),
            dirty_ahead: AtomicBool::new(false),
            parent_dirty_ahead: OnceLock::new(),
            use_local_dirty_ahead: AtomicBool::new(false),
            parent_any_unmapped: Mutex::new(None),
            pre_action: Mutex::new(PreActionSlot::default()),
            has_pre_action: AtomicBool::new(false),
            pre_action_in_flight: AtomicU32::new(0),
            pre_action_done: (Mutex::new(0), Condvar::new()),
            precise_action_fast: OnceLock::new(),
            precise_action_overridden: AtomicBool::new(false),
            precise_action: Mutex::new(None),
            host_flush_filter: OnceLock::new(),
            subpage_handler: Mutex::new(None),
            has_subpage_handler: AtomicBool::new(false),
            on_dirty: Mutex::new(Vec::new()),
            has_on_dirty: AtomicBool::new(false),
            parent_dirty_flag: OnceLock::new(),
            has_custom_parent_signal: AtomicBool::new(false),
            parent_signal: Mutex::new(None),
            initial_regions,
            split_regions: Mutex::new(Vec::new()),
            has_split_regions: AtomicBool::new(false),
            unlinked: AtomicBool::new(false),
            tracking,
        });

        for region in state.initial_regions.as_slice() {
            region.add_handle(Arc::clone(&state));
        }

        Self { state }
    }

    /// Re-check mapping state after publishing to `virtual_regions` so a
    /// concurrent lock-free `MemoryTracking::map`/`unmap` fast-path cannot
    /// slip past this handle unnoticed. `mapped` is the state it was built with.
    fn recheck_mapped(&self, mapped: bool) {
        let state = &self.state;
        let mapped_now = state
            .tracking
            .memory_manager
            .is_range_mapped(state.real_address, state.real_size);
        if mapped_now != mapped {
            state.unmapped.store(!mapped_now, Ordering::Relaxed);
            if mapped_now {
                state.set_dirty(true);
            }
        }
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
        self.state.note_volatility_checked();
        let dirty_or_volatile = self.is_volatile() || self.dirty();
        if self.tracking().frame_number() == 0 {
            self.state.check_count.fetch_add(1, Ordering::Relaxed);
        } else if !dirty_or_volatile {
            self.state.count_clean_check();
        }
        dirty_or_volatile
    }

    /// Side-effect-free check for whether this handle is dirty or volatile.
    ///
    /// Unlike [`Self::dirty_or_volatile`], this does not mark volatility as
    /// checked or advance `check_count` / `clean_frame`, making it safe for
    /// lock-free fast-path clean probes.
    #[inline]
    #[must_use]
    pub fn is_dirty_or_volatile_raw(&self) -> bool {
        self.is_volatile() || self.dirty()
    }

    /// Whether this handle has been promoted to volatile mode.
    #[inline]
    #[must_use]
    pub fn is_volatile(&self) -> bool {
        self.state.is_volatile.load(Ordering::Acquire)
    }

    /// Atomically clear and return the owning multi-region handle's coarse dirty
    /// flag. Lets descriptor pools using `query_modified_seq_with_volatility`
    /// detect non-volatile write faults in O(1) without rescanning clean bitmaps.
    #[inline]
    #[must_use]
    pub fn take_parent_dirty_flag(&self) -> bool {
        self.state
            .parent_dirty_flag
            .get()
            .is_some_and(|flag| flag.swap(false, Ordering::AcqRel))
    }

    /// Keep this handle from becoming volatile, or allow it again.
    ///
    /// Writes to a volatile handle can only be found by comparing its content, which
    /// misses those that do not change it. Does nothing about a handle that is
    /// volatile already: that takes [`Self::demote_volatile`] as well.
    pub fn set_write_tracked_only(&self, value: bool) {
        self.state
            .write_tracked_only
            .store(value, Ordering::Relaxed);
    }

    /// Judge how often this handle is written by the number of clean checks between two
    /// writes, rather than by the number of frames with any, or go back to that.
    ///
    /// For owners that compare the content of a volatile handle in every check, of which
    /// there may be hundreds per frame. A handle that is written every now and then is
    /// better off with a write fault for each, but not one that is written in every frame
    /// or every other one: that is a frequent write however many checks there are. Those
    /// without frames count all checks anyway, but a write is only an infrequent one after
    /// more of them with this.
    pub fn set_count_by_checks(&self, by_checks: bool) {
        self.state.set_count_by_checks(by_checks);
    }

    /// Allow each of `handles`, all of the same tracking, to become dirty although nobody
    /// wrote to it, or do not allow that anymore. New handles do not.
    ///
    /// If the guest writes to one page after the other, one fault is then enough for
    /// several of them. Only for owners that lose nothing by loading a page again that did
    /// not change. Once this returns, no handle becomes dirty that way anymore if it is
    /// not allowed to.
    pub fn set_dirty_ahead(handles: &[Arc<Self>], allowed: bool) {
        let Some(first) = handles.first() else {
            return;
        };
        let _lock = first.tracking().tracking_lock.lock();
        let mut last_shared: Option<&Arc<AtomicBool>> = None;
        for handle in handles {
            handle.state.dirty_ahead.store(allowed, Ordering::Relaxed);
            if !handle.state.use_local_dirty_ahead.load(Ordering::Acquire) {
                if let Some(shared) = handle.state.parent_dirty_ahead.get() {
                    if last_shared.is_none_or(|prev| !Arc::ptr_eq(prev, shared)) {
                        shared.store(allowed, Ordering::Release);
                        last_shared = Some(shared);
                    }
                }
            }
        }
    }

    /// Wire (or rebind on inheritance into a merged [`super::MultiRegionHandle`])
    /// this handle's unmap notification to its parent's shared `any_unmapped` flag.
    ///
    /// Returns `true` if this handle remains mapped after binding, or `false` if
    /// it was already unmapped (preventing a concurrent `signal_mapping_changed(false)`
    /// race from being missed).
    pub(crate) fn set_parent_any_unmapped(&self, flag: Arc<AtomicBool>) -> bool {
        *self.state.parent_any_unmapped.lock() = Some(flag);
        !self.state.unmapped.load(Ordering::Acquire)
    }

    /// Wire this handle's `dirty_ahead` check to its parent
    /// [`super::MultiRegionHandle`]'s shared atomic flag. Returns `false` if
    /// this handle was inherited from an earlier multi-region owner and must
    /// fall back to its per-handle atomic.
    pub(crate) fn set_parent_dirty_ahead(&self, flag: Arc<AtomicBool>) -> bool {
        if self.state.use_local_dirty_ahead.load(Ordering::Acquire) {
            self.state
                .dirty_ahead
                .store(flag.load(Ordering::Acquire), Ordering::Release);
            return false;
        }
        match self.state.parent_dirty_ahead.set(flag) {
            Ok(()) => true,
            Err(flag) => {
                self.state
                    .dirty_ahead
                    .store(flag.load(Ordering::Acquire), Ordering::Release);
                self.state
                    .use_local_dirty_ahead
                    .store(true, Ordering::Release);
                false
            }
        }
    }

    /// Update only this handle's local `dirty_ahead` flag (used as the rare
    /// fallback for inherited handles). Caller MUST hold `tracking_lock` when
    /// disabling `dirty_ahead`.
    #[inline]
    pub(crate) fn set_local_dirty_ahead(&self, allowed: bool) {
        self.state.dirty_ahead.store(allowed, Ordering::Relaxed);
    }

    /// Report the frame that this and all other handles of the same tracking are
    /// checked in. See [`super::MemoryTracking::set_frame_number`].
    #[inline]
    pub fn set_tracking_frame(&self, frame: u32) {
        self.tracking().set_frame_number(frame);
    }

    /// Set how many writes that closely follow each other make this handle volatile
    /// (at least 1).
    ///
    /// Does nothing about a handle that is volatile already.
    pub fn set_volatile_threshold(&self, threshold: u8) {
        self.state
            .volatile_threshold
            .store(threshold.max(1), Ordering::Relaxed);
    }

    /// Return this handle to write tracking if it is volatile, which is also when
    /// this returns `true`.
    ///
    /// See [`super::MultiRegionHandle::demote_volatile_pages`]: the caller has to
    /// compare the content once more.
    #[must_use = "writes racing with the demotion are only found by checking the content again"]
    pub fn demote_volatile(&self) -> bool {
        let tracking = self.tracking();
        let mut pending = Vec::new();
        let lock = tracking.tracking_lock.lock();
        let demoted = self.clear_volatile_and_reprotect(&mut pending);
        flush_batched_reprotects(tracking, &mut pending);
        drop(lock);
        demoted
    }

    /// Like [`Self::demote_volatile`], but records the protection updates in
    /// `batch` so demotions across multiple handles coalesce into a single
    /// `tracking_lock` acquisition and OS protection pass.
    ///
    /// Writes to the demoted handle are not trapped until `batch` is flushed
    /// or dropped; callers MUST flush `batch` before comparing the content
    /// again.
    #[must_use = "writes racing with the demotion are only found by checking the content again"]
    pub fn demote_volatile_deferred<'a>(&'a self, batch: &mut ReprotectBatch<'a>) -> bool {
        if !self.is_volatile() {
            return false;
        }
        let pending = batch.pending_updates(self.tracking());
        self.clear_volatile_and_reprotect(pending)
    }

    /// Have this handle become volatile again as soon as its next write is found to
    /// follow this closely, rather than after as many as it takes otherwise.
    ///
    /// For owners that called [`Self::demote_volatile`] only to find that the guest
    /// keeps writing to it.
    pub fn expect_frequent_writes(&self) {
        if !self.is_volatile() {
            self.state.restart_clean_checks(0);
            self.state
                .volatile_count
                .store(self.state.volatile_threshold() - 1, Ordering::Relaxed);
        }
    }

    /// Set what to call when [`Self::watch_dirty`] asked for it. Only the first one
    /// is used.
    ///
    /// Runs on the thread that makes the handle dirty, which may hold the tracking
    /// lock: it must neither block nor access tracked memory.
    pub fn set_dirty_watcher(&self, watcher: BitmapWatcher) {
        self.state.dirty_bit.read().bitmap.set_watcher(watcher);
    }

    /// Have the watcher called, once, as soon as this handle becomes dirty.
    ///
    /// Returns `false` if it is dirty already, which includes being volatile.
    #[must_use = "the watcher is not called if the handle is dirty already"]
    pub fn watch_dirty(&self) -> bool {
        self.state.dirty_bit.read().bitmap.watch()
    }

    /// Count `checks` that would have found this handle clean, but did not take
    /// place because the owner relies on [`Self::watch_dirty`] instead.
    pub fn note_skipped_clean_checks(&self, mut checks: u32) {
        let threshold = self.state.infrequent_threshold();
        if checks == 0 || self.state.check_count.load(Ordering::Relaxed) >= threshold {
            return;
        }
        if !self.state.counts_every_check() {
            // However many there were, they count at most once per frame.
            let frame = self.tracking().frame_number();
            let last_frame = self.state.clean_frame.swap(frame, Ordering::Relaxed);
            checks = checks.min(frame.wrapping_sub(last_frame));
        }
        let checks = i32::try_from(checks).map_or(threshold, |checks| checks.min(threshold));
        self.state.check_count.fetch_add(checks, Ordering::Relaxed);
    }

    /// [`Self::note_skipped_clean_checks`] for a page of a multi-region handle, which
    /// loses its volatile progress once it was not written for long enough.
    ///
    /// Returns whether further clean checks still have to be counted.
    pub(crate) fn note_skipped_clean_checks_of_page(&self, checks: u32) -> bool {
        if !self.has_volatile_progress() {
            return false;
        }
        self.note_skipped_clean_checks(checks);
        let is_infrequent = self.state.is_infrequent();
        if is_infrequent {
            self.state.volatile_count.store(0, Ordering::Relaxed);
        }
        !is_infrequent
    }

    /// Record a clean sequenced check without writing once enough of them were
    /// counted for the next write to be an infrequent one.
    #[inline]
    pub fn note_clean_check(&self) {
        self.state.note_volatility_checked();
        self.state.count_clean_check();
    }

    /// Whether recent writes moved this handle towards being volatile.
    #[inline]
    pub(crate) fn has_volatile_progress(&self) -> bool {
        self.state.volatile_count.load(Ordering::Relaxed) > 0
    }

    /// [`Self::note_clean_check`] for a multi-region query at
    /// `sequence_number`: counts once per sequence (or frame, if the owner reports
    /// those, unless [`Self::set_count_by_checks`]), and only while the page has volatile
    /// progress to lose, so static pages are never written.
    ///
    /// Returns whether further clean checks still have to be counted.
    #[inline]
    pub(crate) fn note_clean_check_for_seq(&self, sequence_number: i32) -> bool {
        if !self.has_volatile_progress() {
            return false;
        }
        if !self.state.counts_every_check() {
            self.note_clean_check();
        } else if self.sequence_number() != sequence_number {
            self.set_sequence_number(sequence_number);
            self.note_clean_check();
        }
        self.state.check_count.load(Ordering::Relaxed) < self.state.infrequent_threshold()
    }

    /// Wire the parent write-notification directly to an atomic dirty flag so
    /// hot guest write faults avoid locking `parent_signal` or cloning an `Arc`.
    pub(crate) fn set_parent_dirty_flag(&self, dirty: Arc<AtomicBool>) {
        if self.state.has_custom_parent_signal.load(Ordering::Acquire) {
            self.set_parent_dirty_signal(Box::new(move || {
                dirty.store(true, Ordering::Release);
            }));
        } else if let Err(dirty) = self.state.parent_dirty_flag.set(dirty) {
            self.set_parent_dirty_signal(Box::new(move || {
                dirty.store(true, Ordering::Release);
            }));
        }
    }

    /// Set the parent write-notification callback.
    ///
    /// Mirrors C# `Parent` (an `IMultiRegionHandle`): the callback stands in
    /// for `Parent?.SignalWrite()` and is invoked on every write signal.
    pub fn set_parent_dirty_signal(&self, signal: Box<dyn Fn() + Send + Sync>) {
        *self.state.parent_signal.lock() = Some(Arc::from(signal));
        self.state
            .has_custom_parent_signal
            .store(true, Ordering::Release);
    }

    /// Whether a pre-action is currently registered.
    /// Mirrors reading C# `PreAction != null`.
    #[must_use]
    pub fn has_pre_action(&self) -> bool {
        self.state.has_pre_action.load(Ordering::Acquire)
    }

    /// Wire this handle's `pre_action` disarm notifications and armed-bitmap
    /// bit to the parent [`super::MultiRegionHandle`].
    ///
    /// When re-parenting a detached handle away from a previous parent,
    /// materializes any parent-shared action into a standalone callback, clears
    /// the previous parent's armed bit and bumps its counters so it cannot
    /// observe a stale armed state; if this handle already has an armed action,
    /// mirrors it into `parent.armed_words[bit_idx]`.
    pub(crate) fn set_parent_pre_action_tracking(
        &self,
        parent: Arc<ParentPreActionTracking>,
        bit_idx: usize,
    ) {
        let old_parent = {
            let mut guard = self.state.pre_action.lock();
            if matches!(guard.action, ArmedPreAction::ParentShared) {
                let old_action = guard
                    .parent
                    .as_ref()
                    .and_then(|p| p.shared_action.get())
                    .cloned();
                if let Some(action) = old_action {
                    guard.action = ArmedPreAction::Custom(action);
                } else {
                    guard.action = ArmedPreAction::None;
                    self.state.has_pre_action.store(false, Ordering::Release);
                }
            }
            if let Some(ref old_p) = guard.parent {
                old_p.disarm_start_seq.fetch_add(1, Ordering::SeqCst);
                guard.set_parent_armed(false);
            }
            let prev = guard.parent.replace(parent);
            guard.parent_bit_idx = bit_idx;
            if guard.is_armed() {
                guard.set_parent_armed(true);
            }
            prev
        };
        if let Some(old_parent) = old_parent {
            old_parent.fault_ring.record_overflow();
            old_parent.lift_disarm_gen.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Clone the registered pre-action without consuming it.
    /// Mirrors the C# internal `PreAction` getter.
    #[must_use]
    pub(crate) fn pre_action_shared(&self) -> Option<SharedRegionSignal> {
        let guard = self.state.pre_action.lock();
        let action = match &guard.action {
            ArmedPreAction::None => None,
            ArmedPreAction::ParentShared => guard
                .parent
                .as_ref()
                .and_then(|p| p.shared_action.get())
                .cloned(),
            ArmedPreAction::Custom(a) => Some(Arc::clone(a)),
        };
        drop(guard);
        action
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

    /// [`Self::reprotect`] as part of `batch`, which has to be flushed before anyone
    /// looks at the memory.
    pub fn reprotect_batched<'a>(&'a self, as_dirty: bool, batch: &mut ReprotectBatch<'a>) {
        if !self.is_volatile() {
            let pending = batch.pending_updates(self.tracking());
            self.reprotect_deferred(as_dirty, false, pending);
        }
    }

    /// Reprotect with an explicit consecutive-check flag.
    ///
    /// Mirrors C# `Reprotect(bool asDirty, bool consecutiveCheck)` (used by
    /// sequenced queries for volatile detection).
    pub fn reprotect_with_check(&self, as_dirty: bool, consecutive_check: bool) {
        self.state.note_volatility_checked();
        self.state.reprotect(as_dirty, consecutive_check);
    }

    /// [`Self::reprotect_with_check`] as part of `batch`, which has to be
    /// flushed before anyone looks at the memory.
    pub fn reprotect_batched_with_check<'a>(
        &'a self,
        as_dirty: bool,
        consecutive_check: bool,
        batch: &mut ReprotectBatch<'a>,
    ) {
        self.state.note_volatility_checked();
        if !self.is_volatile() {
            let pending = batch.pending_updates(self.tracking());
            self.reprotect_deferred(as_dirty, consecutive_check, pending);
        }
    }

    /// [`Self::reprotect_with_check`] recording deferred protection updates
    /// (caller MUST hold `tracking().tracking_lock`).
    pub(crate) fn reprotect_with_check_deferred(
        &self,
        as_dirty: bool,
        consecutive_check: bool,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        self.state.note_volatility_checked();
        self.state
            .reprotect_deferred(as_dirty, consecutive_check, pending);
    }

    /// Return a volatile handle to write tracking, recording deferred
    /// protection updates (caller MUST hold `tracking().tracking_lock`).
    /// Returns whether the handle changed.
    pub(crate) fn clear_volatile_and_reprotect(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) -> bool {
        self.state.clear_volatile_and_reprotect(pending)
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

    /// Batched parent-shared arm variant with zero per-page `Arc::clone` and
    /// deferred per-word `armed_words` bitmap update.
    pub(crate) fn arm_pre_action_parent_shared_deferred_bitmap(
        &self,
        expected_parent: &Arc<ParentPreActionTracking>,
        action: &SharedRegionSignal,
    ) -> (bool, bool) {
        self.state
            .arm_pre_action_parent_shared_deferred_bitmap(expected_parent, action)
    }

    /// Batched custom-action arm variant with deferred per-word `armed_words`
    /// bitmap update.
    pub(crate) fn arm_pre_action_custom_deferred_bitmap(
        &self,
        expected_parent: &Arc<ParentPreActionTracking>,
        action: &SharedRegionSignal,
    ) -> (bool, bool) {
        self.state
            .arm_pre_action_custom_deferred_bitmap(expected_parent, action)
    }

    /// Reconciles this handle's bit in `expected_parent.armed_words` under
    /// `pre_action.lock()` after a concurrent disarm race.
    pub(crate) fn reconcile_parent_armed_bit(
        &self,
        expected_parent: &Arc<ParentPreActionTracking>,
    ) {
        self.state.reconcile_parent_armed_bit(expected_parent);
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

    /// Clone the underlying shared [`RegionHandleState`] handle.
    pub(crate) fn state_arc(&self) -> Arc<RegionHandleState> {
        Arc::clone(&self.state)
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

    /// Collect deferred protection updates right after arming a `pre_action`
    /// on this handle (caller MUST hold `tracking().tracking_lock`).
    pub(crate) fn update_regions_protection_for_arm_deferred(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
    ) {
        self.state
            .update_regions_protection_for_arm_deferred(pending);
    }

    /// Unlink this handle from its virtual regions, recording the protection
    /// updates in `pending` and the regions left without handles in `empty`
    /// for the caller to apply and remove. Dropping the handle afterwards has
    /// nothing left to do. Caller MUST hold `tracking().tracking_lock`.
    pub(crate) fn unlink_deferred(
        &self,
        pending: &mut Vec<(u64, u64, MemoryPermission, bool)>,
        empty: &mut Vec<Arc<VirtualRegion>>,
    ) {
        if self.state.unlinked.swap(true, Ordering::AcqRel) {
            return;
        }
        for region in self.state.initial_regions.as_slice() {
            if region.remove_handle_deferred(&self.state, pending) {
                empty.push(Arc::clone(region));
            }
        }
        if self.state.has_split_regions.swap(false, Ordering::AcqRel) {
            let split = std::mem::take(&mut *self.state.split_regions.lock());
            for region in split {
                if region.remove_handle_deferred(&self.state, pending) {
                    empty.push(region);
                }
            }
        }
    }

    /// Register an action to perform when the tracked region is read or
    /// written. The action is automatically removed after it runs.
    ///
    /// Mirrors C# `RegisterAction`.
    pub fn register_action(&self, action: RegionSignal) {
        self.state.register_action_shared(Arc::from(action));
    }

    /// Register a shared pre-action callback only when no action is currently
    /// armed, updating OS page protections if installed.
    pub fn arm_action(&self, action: &Arc<dyn Fn(u64, u64) + Send + Sync>) {
        if !self.has_pre_action() && self.arm_pre_action_shared_flag(action) {
            self.state.apply_arm_protection_inline();
        }
    }

    /// Collect deferred protection updates right after arming a `pre_action` on
    /// this handle. Caller MUST hold `tracking().tracking_lock`.
    #[inline]
    pub(crate) fn for_each_arm_protection_update(
        &self,
        emit: impl FnMut(u64, u64, MemoryPermission, bool),
    ) {
        self.state.for_each_arm_protection_update(emit);
    }

    /// Register a shared pre-action callback only when no action is armed,
    /// deferring OS page protection updates into `batch`.
    ///
    /// Lets multiple single-page and granular handles coalesce into one
    /// `tracking_lock` acquisition and batched reprotect flush.
    pub fn arm_action_batched<'a>(
        &'a self,
        action: &Arc<dyn Fn(u64, u64) + Send + Sync>,
        batch: &mut ReprotectBatch<'a>,
    ) {
        if !self.has_pre_action() && self.arm_pre_action_shared_flag(action) {
            let pending = batch.pending_updates(self.tracking());
            self.state
                .update_regions_protection_for_arm_deferred(pending);
        }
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
        self.register_precise_action_shared(Arc::from(action));
    }

    /// Shared variant of [`Self::register_precise_action`] storing the first
    /// action in the lock-free `OnceLock` fast slot and falling back to the
    /// mutex only if overwritten.
    pub(crate) fn register_precise_action_shared(&self, action: SharedPreciseRegionSignal) {
        if let Err(action) = self.state.precise_action_fast.set(action) {
            *self.state.precise_action.lock() = Some(action);
            self.state
                .precise_action_overridden
                .store(true, Ordering::Release);
        }
    }

    /// Register the predicate deciding whether a host access with an exact
    /// extent has to run an armed `pre_action` first. Set once per handle;
    /// later registrations are ignored.
    pub fn register_host_flush_filter(&self, filter: SharedHostFlushFilter) {
        let _ = self.state.host_flush_filter.set(filter);
    }

    /// Register (or replace, when a handle is inherited by a merged owner) the
    /// [`SubPageHandler`] enabling instruction-level sub-page fault emulation
    /// on read+write-protected (`NONE`) pages.
    pub fn register_subpage_handler(&self, handler: Arc<dyn SubPageHandler>) {
        *self.state.subpage_handler.lock() = Some(handler);
        self.state
            .has_subpage_handler
            .store(true, Ordering::Release);
    }

    /// Register an action to perform when the region is written to. This
    /// action is not removed when it is called - it is called each time the
    /// dirty flag is set.
    ///
    /// Mirrors C# `RegisterDirtyEvent`.
    pub fn register_dirty_event(&self, action: Box<dyn Fn() + Send + Sync>) {
        self.state.on_dirty.lock().push(Arc::from(action));
        self.state.has_on_dirty.store(true, Ordering::Release);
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

    /// Clear this handle's pending `pre_action` if idle and `should_clear()` holds,
    /// deferring OS page protection updates into `batch`.
    pub fn clear_pre_action_if_idle_batched<'a>(
        &'a self,
        should_clear: &dyn Fn() -> bool,
        batch: &mut ReprotectBatch<'a>,
    ) -> bool {
        let cleared = self.clear_pre_action_flag_if_idle(should_clear);
        if cleared {
            let pending = batch.pending_updates(self.tracking());
            self.update_regions_protection_deferred(pending);
        }
        cleared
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
        // Already unlinked by `unlink_deferred`.
        if self.state.unlinked.load(Ordering::Acquire) {
            return;
        }

        let tracking = Arc::clone(&self.state.tracking);
        let _lock = tracking.tracking_lock.lock();
        if self.state.unlinked.swap(true, Ordering::AcqRel) {
            return;
        }

        for region in self.state.initial_regions.as_slice() {
            region.remove_handle(&self.state, &tracking);
        }
        if self.state.has_split_regions.swap(false, Ordering::AcqRel) {
            let split: Vec<Arc<VirtualRegion>> =
                std::mem::take(&mut *self.state.split_regions.lock());
            for region in &split {
                region.remove_handle(&self.state, &tracking);
            }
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

    /// Write to the page of `handle`, and consume that like its owner does.
    fn write_and_consume(tracking: &MemoryTracking, handle: &RegionHandle) {
        assert!(tracking.virtual_memory_event(handle.address(), 4, true, false, None, false));
        assert!(handle.dirty_or_volatile());
        handle.reprotect(false);
    }

    #[test]
    fn volatile_handle_is_demoted_and_watched() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let calls = Arc::new(AtomicU32::new(0));
        let counter = Arc::clone(&calls);
        handle.set_dirty_watcher(Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        }));
        assert!(!handle.demote_volatile(), "not volatile");
        for _ in 0..3 {
            assert!(!handle.is_volatile());
            write_and_consume(&tracking, &handle);
        }
        assert!(handle.is_volatile());
        assert!(!handle.watch_dirty());

        assert!(handle.demote_volatile());
        assert!(!handle.is_volatile() && !handle.dirty());
        assert_eq!(handle.required_permission(), MemoryPermission::READ);
        assert!(handle.watch_dirty());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        write_and_consume(&tracking, &handle);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!handle.is_volatile() && handle.watch_dirty());

        // One that the owner has to know all writes of stays tracked.
        handle.set_write_tracked_only(true);
        for _ in 0..10 {
            write_and_consume(&tracking, &handle);
            assert!(!handle.is_volatile());
        }
    }

    #[test]
    fn volatile_threshold_is_adjustable() {
        let tracking = make_tracking();
        for threshold in [0, 1, 2, VOLATILE_THRESHOLD, 6] {
            let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
            if threshold != VOLATILE_THRESHOLD {
                handle.set_volatile_threshold(threshold);
            }
            for _ in 0..threshold.max(1) {
                assert!(!handle.is_volatile(), "too early for {threshold}");
                assert!(tracking.virtual_memory_event(0x1000, 4, true, false, None, false));
                assert!(handle.can_consume_ahead(), "{threshold}");
                handle.reprotect_with_check(false, true);
            }
            assert!(handle.is_volatile(), "too late for {threshold}");

            // A single write is enough for one that is known to be written a lot.
            assert!(handle.demote_volatile());
            handle.expect_frequent_writes();
            write_and_consume(&tracking, &handle);
            assert!(handle.is_volatile(), "{threshold}");
        }
    }

    #[test]
    fn skipped_clean_checks_count_like_real_ones() {
        let tracking = make_tracking();
        // `write_and_consume`'s `dirty_or_volatile()` adds 1 check when `frame_number == 0`,
        // so `CHECK_COUNT_FOR_INFREQUENT - 2` skipped checks stay frequent while `- 1` hits
        // the infrequent threshold.
        let infrequent = u32::try_from(CHECK_COUNT_FOR_INFREQUENT).unwrap();
        for (skipped, volatile) in [
            (0, true),
            (infrequent - 2, true),
            (infrequent - 1, false),
            (u32::MAX, false),
        ] {
            let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
            for _ in 0..5 {
                handle.note_skipped_clean_checks(skipped);
                write_and_consume(&tracking, &handle);
            }
            assert_eq!(handle.is_volatile(), volatile, "{skipped} skipped");
        }
    }

    /// Ways in which the owner of a handle finds it clean.
    const CLEAN_CHECKS: [fn(&RegionHandle, i32); 3] = [
        |handle, _| {
            let _ = handle.dirty_or_volatile();
        },
        |handle, _| handle.note_clean_check(),
        |handle, sequence| {
            handle.note_clean_check_for_seq(sequence);
        },
    ];

    /// Go through `frames` frames after `frame`, with 200 sequences in each.
    fn check_for_frames(
        handle: &RegionHandle,
        check: fn(&RegionHandle, i32),
        frame: &mut u32,
        frames: u32,
    ) {
        for _ in 0..frames {
            *frame += 1;
            handle.set_tracking_frame(*frame);
            let first = i32::try_from(*frame).unwrap() * 200;
            for sequence in first..first + 200 {
                check(handle, sequence);
            }
        }
    }

    #[test]
    fn sequences_within_a_frame_count_as_one_clean_check() {
        for check in CLEAN_CHECKS {
            let tracking = make_tracking();
            let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
            let mut frame = 1;
            handle.set_tracking_frame(frame);
            write_and_consume(&tracking, &handle);
            let check_count = || handle.state.check_count.load(Ordering::Relaxed);

            // The frame of the write itself does not count.
            for sequence in 0..200 {
                check(&handle, sequence);
            }
            assert_eq!(check_count(), 0);
            for expected in 1..=CHECK_FRAMES_FOR_INFREQUENT + 3 {
                check_for_frames(&handle, check, &mut frame, 1);
                assert_eq!(check_count(), expected.min(CHECK_FRAMES_FOR_INFREQUENT));
            }
        }
    }

    #[test]
    fn frame_paced_ring_writes_make_handles_volatile() {
        let infrequent_frames = u32::try_from(CHECK_FRAMES_FOR_INFREQUENT).unwrap();
        for check in CLEAN_CHECKS {
            for (slots, volatile) in [
                (1, true),
                (2, true),
                (3, true),
                (4, true),
                (infrequent_frames - 1, true),
                (infrequent_frames, false),
            ] {
                let tracking = make_tracking();
                let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
                let mut frame = 0;
                for _ in 0..VOLATILE_THRESHOLD {
                    assert!(!handle.is_volatile(), "too early for {slots} slots");
                    // Checked before the write as well, once there was one.
                    check_for_frames(&handle, check, &mut frame, slots);
                    write_and_consume(&tracking, &handle);
                }
                assert_eq!(handle.is_volatile(), volatile, "{slots} slots");
            }

            // Without frames, that many checks make every write a rare one.
            let tracking = make_tracking();
            let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
            let checks = CHECK_COUNT_FOR_INFREQUENT + 1;
            for cycle in 0..20 {
                write_and_consume(&tracking, &handle);
                for sequence in 0..checks {
                    check(&handle, cycle * checks + sequence);
                }
            }
            assert!(!handle.is_volatile());
        }
    }

    #[test]
    fn static_handles_stay_write_tracked_with_frames() {
        let infrequent_frames = u32::try_from(CHECK_FRAMES_FOR_INFREQUENT).unwrap();
        for check in CLEAN_CHECKS {
            let tracking = make_tracking();
            let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
            let mut frame = 1;
            handle.set_tracking_frame(frame);
            write_and_consume(&tracking, &handle);
            check_for_frames(&handle, check, &mut frame, infrequent_frames);
            assert!(!handle.is_volatile() && !handle.dirty());
            assert_eq!(handle.required_permission(), MemoryPermission::READ);

            // Neither do later writes add up, if there is enough time in between.
            for _ in 0..10 {
                write_and_consume(&tracking, &handle);
                assert!(!handle.is_volatile());
                check_for_frames(&handle, check, &mut frame, infrequent_frames);
            }
        }
    }

    #[test]
    fn demoted_handles_need_frequent_writes_across_frames() {
        let infrequent_frames = u32::try_from(CHECK_FRAMES_FOR_INFREQUENT).unwrap();
        for check in CLEAN_CHECKS {
            let tracking = make_tracking();
            let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
            let mut frame = 0;
            for _ in 0..VOLATILE_THRESHOLD {
                check_for_frames(&handle, check, &mut frame, 1);
                write_and_consume(&tracking, &handle);
            }
            assert!(handle.is_volatile());
            assert!(handle.demote_volatile());

            // The first write follows a long quiet period, so it doesn't count.
            write_and_consume(&tracking, &handle);
            assert!(!handle.has_volatile_progress());
            for _ in 0..VOLATILE_THRESHOLD {
                assert!(!handle.is_volatile());
                check_for_frames(&handle, check, &mut frame, 3);
                write_and_consume(&tracking, &handle);
            }
            assert!(handle.is_volatile());

            // Writes that are too far apart don't count either.
            assert!(handle.demote_volatile());
            for _ in 0..10 {
                write_and_consume(&tracking, &handle);
                assert!(!handle.is_volatile());
                check_for_frames(&handle, check, &mut frame, infrequent_frames);
            }

            // Unless the owner expects more of them.
            handle.expect_frequent_writes();
            check_for_frames(&handle, check, &mut frame, 3);
            write_and_consume(&tracking, &handle);
            assert!(handle.is_volatile());
        }
    }

    /// Owners that wait for the dirty event or flag would miss writes to a volatile
    /// handle.
    #[test]
    fn handles_not_checked_for_volatility_never_become_volatile_with_frames() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        for frame in 1..=100 {
            handle.set_tracking_frame(frame);
            assert!(tracking.virtual_memory_event(0x1000, 4, true, false, None, false));
            assert!(handle.dirty(), "write in frame {frame} is noticed");
            handle.reprotect(false);
            assert!(!handle.is_volatile() && !handle.dirty());
            assert_eq!(handle.required_permission(), MemoryPermission::READ);
        }
    }

    #[test]
    fn skipped_clean_checks_count_once_per_frame() {
        // Frames between two writes, and how many checks were skipped in them.
        let infrequent = u32::try_from(CHECK_FRAMES_FOR_INFREQUENT).unwrap();
        for (frames, skipped, volatile) in [
            (0, 1000, true),
            (3, 1000, true),
            (3, u32::MAX, true),
            (infrequent, 1000, false),
            (infrequent, infrequent - 1, true),
            (infrequent + 100, infrequent, false),
            (infrequent + 100, 0, true),
        ] {
            let tracking = make_tracking();
            let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
            let mut frame = 1;
            handle.set_tracking_frame(frame);
            write_and_consume(&tracking, &handle);
            for _ in 0..5 {
                frame += frames;
                handle.set_tracking_frame(frame);
                handle.note_skipped_clean_checks(skipped);
                // Nothing was skipped since.
                handle.note_skipped_clean_checks(0);
                write_and_consume(&tracking, &handle);
            }
            assert_eq!(
                handle.is_volatile(),
                volatile,
                "{skipped} skipped in {frames} frames"
            );
        }
    }

    /// A page that is written once in a number of frames, and checked a number of times in
    /// each of them.
    #[test]
    fn check_paced_handles_become_volatile_by_checks_rather_than_frames() {
        for check in CLEAN_CHECKS {
            let is_volatile_after = |by_checks: bool, frames: u32, checks: i32| {
                let tracking = make_tracking();
                let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
                handle.set_count_by_checks(by_checks);
                for frame in 1..=10 * frames {
                    handle.set_tracking_frame(frame);
                    if frame % frames == 0 {
                        write_and_consume(&tracking, &handle);
                    }
                    for sequence in 0..checks {
                        check(&handle, i32::try_from(frame).unwrap() * 200 + sequence);
                    }
                }
                handle.is_volatile()
            };
            for (frames, checks, volatile) in [
                (1, 0, true),
                (1, 200, true),
                (2, 200, true),
                (3, 21, true),
                (3, 22, false),
                (3, 200, false),
            ] {
                assert_eq!(
                    is_volatile_after(true, frames, checks),
                    volatile,
                    "{checks} checks in each of {frames} frames"
                );
                // The others only count one per frame, however many there are.
                assert!(is_volatile_after(false, frames, checks), "{checks} checks");
            }
        }
    }

    #[test]
    fn check_paced_handles_count_all_skipped_checks() {
        for (frames, skipped, volatile) in [
            (3, 0, true),
            (3, 63, true),
            (3, 64, false),
            (3, u32::MAX, false),
            // That is often enough by itself.
            (1, u32::MAX, true),
            (2, u32::MAX, true),
        ] {
            let tracking = make_tracking();
            let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
            handle.set_count_by_checks(true);
            for write in 1..=10 {
                handle.set_tracking_frame(write * frames);
                handle.note_skipped_clean_checks(skipped);
                write_and_consume(&tracking, &handle);
            }
            assert_eq!(
                handle.is_volatile(),
                volatile,
                "{skipped} skipped in {frames} frames"
            );
        }
    }

    #[test]
    fn changing_what_is_counted_only_keeps_whether_it_was_enough() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 0, RegionFlags::NONE);
        let check_count = || handle.state.check_count.load(Ordering::Relaxed);
        let mut frame = 1;
        handle.set_tracking_frame(frame);
        write_and_consume(&tracking, &handle);

        let quiet_frames = u32::try_from(CHECK_FRAMES_FOR_INFREQUENT).unwrap();
        check_for_frames(&handle, CLEAN_CHECKS[1], &mut frame, quiet_frames - 1);
        assert_eq!(check_count(), CHECK_FRAMES_FOR_INFREQUENT - 1);
        handle.set_count_by_checks(false);
        assert_eq!(check_count(), CHECK_FRAMES_FOR_INFREQUENT - 1, "no change");
        handle.set_count_by_checks(true);
        assert_eq!(check_count(), 0);

        // A single frame has enough of them.
        check_for_frames(&handle, CLEAN_CHECKS[1], &mut frame, 1);
        assert_eq!(check_count(), BDA_CHECK_COUNT_FOR_INFREQUENT);
        handle.set_count_by_checks(false);
        assert_eq!(check_count(), CHECK_FRAMES_FOR_INFREQUENT);
        handle.set_count_by_checks(true);
        assert_eq!(check_count(), BDA_CHECK_COUNT_FOR_INFREQUENT);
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

    /// Write to and consume `handle` until it is volatile.
    fn make_volatile(tracking: &MemoryTracking, handle: &RegionHandle) {
        for _ in 0..VOLATILE_THRESHOLD {
            assert!(!handle.is_volatile());
            assert!(tracking.virtual_memory_event(0x1000, 4, true, false, None, true));
            handle.reprotect_with_check(false, true);
        }
        assert!(handle.is_volatile());
        assert_eq!(handle.required_permission(), MemoryPermission::READ_WRITE);
    }

    #[test]
    fn arming_preserves_volatility_but_blocks_access() {
        type Arm<'a> = &'a dyn Fn(&RegionHandle) -> bool;

        let tracking = make_tracking();
        let action: SharedRegionSignal = Arc::new(|_, _| {});
        let arms: [Arm<'_>; 2] = [
            &|handle| handle.arm_pre_action_shared_flag(&action),
            &|handle| handle.set_pre_action_shared_flag(Arc::clone(&action)),
        ];
        for arm in arms {
            let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
            handle.reprotect(false);
            make_volatile(&tracking, &handle);

            assert!(arm(&handle));
            assert!(handle.is_volatile());
            assert!(handle.dirty(), "stays latched");
            assert_eq!(handle.required_permission(), MemoryPermission::NONE);
            // Neither checking the page nor a neighbor's read-ahead opens it up.
            handle.reprotect_with_check(false, true);
            assert!(!handle.can_consume_ahead());
            assert_eq!(handle.required_permission(), MemoryPermission::NONE);

            // It is writable again as soon as the action has run.
            assert!(tracking.virtual_memory_event(0x1000, 4, false, false, None, true));
            assert!(!handle.has_pre_action());
            assert!(handle.is_volatile());
            assert_eq!(handle.required_permission(), MemoryPermission::READ_WRITE);
        }
    }

    #[test]
    fn volatile_pages_stay_blocked_while_their_action_runs() {
        let tracking = make_tracking();
        let handle = Arc::new(tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE));
        handle.reprotect(false);
        make_volatile(&tracking, &handle);

        let seen = Arc::new(Mutex::new(None));
        let (weak, s) = (Arc::downgrade(&handle), Arc::clone(&seen));
        let action: SharedRegionSignal = Arc::new(move |_, _| {
            *s.lock() = weak.upgrade().map(|handle| handle.required_permission());
        });
        assert!(handle.arm_pre_action_shared_flag(&action));
        assert!(tracking.virtual_memory_event(0x1000, 4, true, false, None, true));
        assert_eq!(*seen.lock(), Some(MemoryPermission::NONE));
        assert_eq!(handle.required_permission(), MemoryPermission::READ_WRITE);
    }

    #[test]
    fn arm_action_batched_coalesces_adjacent_single_page_handles() {
        type ReprotectCall = (u64, u64, MemoryPermission, bool);

        struct RecordingMemory {
            calls: Arc<Mutex<Vec<ReprotectCall>>>,
        }

        impl TrackableMemory for RecordingMemory {
            fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
                true
            }
            fn tracking_reprotect(&self, va: u64, size: u64, perm: MemoryPermission, guest: bool) {
                self.calls.lock().push((va, size, perm, guest));
            }
        }

        let calls = Arc::new(Mutex::new(Vec::new()));
        let tracking = MemoryTracking::new(
            Box::new(RecordingMemory {
                calls: Arc::clone(&calls),
            }),
            4096,
            false,
        );
        let h1 = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        let h2 = tracking.begin_tracking(0x2000, 0x1000, 2, RegionFlags::NONE);
        let h3 = tracking.begin_tracking(0x3000, 0x1000, 3, RegionFlags::NONE);
        h1.reprotect(false);
        h2.reprotect(false);
        h3.reprotect(false);
        calls.lock().clear();

        let action: SharedRegionSignal = Arc::new(|_, _| {});
        let scratch = {
            let mut batch = ReprotectBatch::with_pending(Vec::with_capacity(8));
            h1.arm_action_batched(&action, &mut batch);
            h2.arm_action_batched(&action, &mut batch);
            h3.arm_action_batched(&action, &mut batch);
            // No OS protection call fires until the batch flushes.
            assert!(calls.lock().is_empty());
            batch.into_pending()
        };
        assert_eq!(scratch, [] as [ReprotectCall; 0]);
        assert!(scratch.capacity() >= 8);
        assert!(h1.has_pre_action() && h2.has_pre_action() && h3.has_pre_action());
        let recorded = calls.lock().clone();
        assert_eq!(
            recorded,
            vec![
                (0x1000, 0x3000, MemoryPermission::NONE, false),
                (0x1000, 0x3000, MemoryPermission::NONE, true),
            ]
        );
    }

    #[test]
    fn is_dirty_or_volatile_raw_does_not_bump_check_count() {
        let tracking = make_tracking();
        let handle = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        handle.reprotect(false);

        // Frame 0: clean probe via `is_dirty_or_volatile_raw` must not bump
        // `check_count` or mark `volatility_checked`.
        assert_eq!(handle.state.check_count.load(Ordering::Relaxed), 0);
        assert!(!handle.state.volatility_checked.load(Ordering::Relaxed));
        for _ in 0..8 {
            assert!(!handle.is_dirty_or_volatile_raw());
        }
        assert_eq!(handle.state.check_count.load(Ordering::Relaxed), 0);
        assert!(!handle.state.volatility_checked.load(Ordering::Relaxed));

        // Frame > 0: clean probe still leaves `check_count` and `clean_frame` untouched.
        tracking.set_frame_number(5);
        assert!(!handle.is_dirty_or_volatile_raw());
        assert_eq!(handle.state.check_count.load(Ordering::Relaxed), 0);
        assert!(!handle.state.volatility_checked.load(Ordering::Relaxed));

        // Dirty handle reports `true` without side effects.
        handle.force_dirty();
        assert!(handle.is_dirty_or_volatile_raw());
        assert_eq!(handle.state.check_count.load(Ordering::Relaxed), 0);
        assert!(!handle.state.volatility_checked.load(Ordering::Relaxed));

        // Contrast: `dirty_or_volatile()` DOES advance `check_count` and `volatility_checked`.
        handle.reprotect(false);
        assert!(!handle.dirty_or_volatile());
        assert_eq!(handle.state.check_count.load(Ordering::Relaxed), 1);
        assert!(handle.state.volatility_checked.load(Ordering::Relaxed));

        // Volatile handle reports `true` without side effects.
        tracking.set_frame_number(0);
        make_volatile(&tracking, &handle);
        let after_volatile = handle.state.check_count.load(Ordering::Relaxed);
        assert!(handle.is_dirty_or_volatile_raw());
        assert_eq!(
            handle.state.check_count.load(Ordering::Relaxed),
            after_volatile
        );
    }

    #[test]
    fn demote_volatile_deferred_coalesces_adjacent_single_page_handles() {
        type ReprotectCall = (u64, u64, MemoryPermission, bool);

        struct RecordingMemory {
            calls: Arc<Mutex<Vec<ReprotectCall>>>,
        }

        impl TrackableMemory for RecordingMemory {
            fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
                true
            }
            fn tracking_reprotect(&self, va: u64, size: u64, perm: MemoryPermission, guest: bool) {
                self.calls.lock().push((va, size, perm, guest));
            }
        }

        let calls = Arc::new(Mutex::new(Vec::new()));
        let tracking = MemoryTracking::new(
            Box::new(RecordingMemory {
                calls: Arc::clone(&calls),
            }),
            4096,
            false,
        );
        let h1 = tracking.begin_tracking(0x1000, 0x1000, 1, RegionFlags::NONE);
        let h2 = tracking.begin_tracking(0x2000, 0x1000, 2, RegionFlags::NONE);
        h1.reprotect(false);
        h2.reprotect(false);
        for _ in 0..VOLATILE_THRESHOLD {
            assert!(tracking.virtual_memory_event(0x1000, 4, true, false, None, true));
            h1.reprotect_with_check(false, true);
            assert!(tracking.virtual_memory_event(0x2000, 4, true, false, None, true));
            h2.reprotect_with_check(false, true);
        }
        assert!(h1.is_volatile() && h2.is_volatile());
        calls.lock().clear();

        {
            let mut batch = ReprotectBatch::new();
            assert!(h1.demote_volatile_deferred(&mut batch));
            assert!(h2.demote_volatile_deferred(&mut batch));
            // Second deferred demote on an already-demoted handle returns `false`.
            assert!(!h1.demote_volatile_deferred(&mut batch));
            assert!(calls.lock().is_empty());
        }

        assert!(!h1.is_volatile() && !h2.is_volatile());
        assert_eq!(
            *calls.lock(),
            vec![
                (0x1000, 0x2000, MemoryPermission::READ, false),
                (0x1000, 0x2000, MemoryPermission::READ, true),
            ]
        );
    }
}
