// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![allow(dead_code)]
//! A tracking handle for a texture group, representing a range of views in a
//! storage texture.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.TextureGroupHandle`.
//!
//! Retains a list of overlapping texture views, a modified flag, and tracking
//! for each CPU VA range that the views cover. Also tracks copy dependencies
//! to other handles that must be kept in sync before use.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use parking_lot::Mutex;
use ryujinx_memory::tracking::RegionHandle;

use super::texture_dependency::TextureDependency;

// -- Constants --

pub(super) const FLUSH_BALANCE_INCREMENT: i32 = 6;
pub(super) const FLUSH_BALANCE_WRITE_COST: i32 = 1;
pub(super) const FLUSH_BALANCE_THRESHOLD: i32 = 7;
pub(super) const FLUSH_BALANCE_MAX: i32 = 60;
pub(super) const FLUSH_BALANCE_MIN: i32 = -10;

/// Mutable state accessed from both GPU and tracking-signal threads.
struct HandleState {
    /// The sync number last registered.
    registered_sync: u64,
    /// Buffer sync number.
    registered_buffer_sync: u64,
    /// Buffer guest sync number.
    registered_buffer_guest_sync: u64,
    /// Sync number when last modified by GPU.
    modified_sync: u64,
    /// Whether a sync action is currently registered.
    sync_action_registered: bool,
    /// A handle that must be copied from before use (deferred copy source).
    deferred_copy: Option<*const TextureGroupHandle>,
}

// SAFETY: deferred_copy raw pointer is managed deterministically
// through the copy dependency lifecycle.
unsafe impl Send for HandleState {}
unsafe impl Sync for HandleState {}

/// A tracking handle for a texture group, representing a contiguous range
/// of slices within the storage texture.
pub struct TextureGroupHandle {
    // -- Immutable identity --
    /// Byte offset from start of storage.
    offset: i32,
    /// Size in bytes covered by this handle.
    size: i32,
    /// Base slice index.
    base_slice: i32,
    /// Number of slices covered.
    slice_count: i32,
    /// First layer in the storage texture.
    first_layer: i32,
    /// First mip level in the storage texture.
    first_level: i32,

    // -- CPU memory tracking handles --
    handles: Vec<RegionHandle>,

    // -- Thread-safe atomic state --
    /// Whether this handle has been modified by GPU.
    modified: AtomicBool,
    /// Whether a tracking action is currently registered (0 or 1).
    action_registered: AtomicI32,
    /// Lock-free mirror of [`HandleState::sync_action_registered`].
    sync_action_registered_fast: AtomicBool,
    /// Lock-free mirror of `!dependencies.is_empty()` so >99% of RTs skip `dependencies.lock()`.
    has_dependencies: AtomicBool,
    /// Bind count (how many times this handle is currently bound).
    bind_count: AtomicI32,
    /// Balance of synced writes to flushes (determines flush buffer usage).
    flush_balance: AtomicI32,

    // -- Mutex-protected state --
    state: Mutex<HandleState>,

    // -- Overlaps (separate lock, accessed from signal handlers) --
    /// Textures that overlap with this handle's range.
    /// Uses a separate Mutex because `DirtyAction` (signal handler) reads this.
    overlaps: Mutex<Vec<OverlapEntry>>,

    // -- Dependencies (separate lock) --
    /// Copy dependencies to handles in other texture groups.
    dependencies: Mutex<Vec<Box<TextureDependency>>>,
}

/// An entry in the overlaps list. Stores enough info to signal the texture.
///
/// We avoid storing `Arc<Texture<R>>` here to keep this type non-generic.
/// Instead we store a callback that signals the texture dirty.
pub struct OverlapEntry {
    /// Callback to signal the overlapping texture as dirty.
    pub(crate) signal_dirty: Box<dyn Fn() + Send + Sync>,
}

impl TextureGroupHandle {
    /// Create a new texture group handle.
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn new(
        offset: i32,
        size: i32,
        first_layer: i32,
        first_level: i32,
        base_slice: i32,
        slice_count: i32,
        handles: Vec<RegionHandle>,
        is_linear: bool,
    ) -> Self {
        let initial_flush_balance = if is_linear {
            // Linear textures are presumed to be used for readback initially.
            FLUSH_BALANCE_THRESHOLD + FLUSH_BALANCE_INCREMENT
        } else {
            0
        };

        Self {
            offset,
            size,
            base_slice,
            slice_count,
            first_layer,
            first_level,
            handles,
            modified: AtomicBool::new(false),
            action_registered: AtomicI32::new(0),
            sync_action_registered_fast: AtomicBool::new(false),
            has_dependencies: AtomicBool::new(false),
            bind_count: AtomicI32::new(0),
            flush_balance: AtomicI32::new(initial_flush_balance),
            state: Mutex::new(HandleState {
                registered_sync: 0,
                registered_buffer_sync: u64::MAX,
                registered_buffer_guest_sync: u64::MAX,
                modified_sync: 0,
                sync_action_registered: false,
                deferred_copy: None,
            }),
            overlaps: Mutex::new(Vec::new()),
            dependencies: Mutex::new(Vec::new()),
        }
    }

    // -- Accessors --

    /// Byte offset from the start of the storage.
    pub(crate) const fn offset(&self) -> i32 {
        self.offset
    }

    /// Size in bytes covered by this handle.
    pub(crate) const fn size(&self) -> i32 {
        self.size
    }

    /// Base slice index for this handle.
    pub(crate) const fn base_slice(&self) -> i32 {
        self.base_slice
    }

    /// Number of slices covered by this handle.
    pub(crate) const fn slice_count(&self) -> i32 {
        self.slice_count
    }

    /// First layer.
    pub(crate) const fn first_layer(&self) -> i32 {
        self.first_layer
    }

    /// First mip level.
    pub(crate) const fn first_level(&self) -> i32 {
        self.first_level
    }

    /// Whether the handle is modified.
    pub(crate) fn modified(&self) -> bool {
        self.modified.load(Ordering::Acquire)
    }

    /// Set the modified flag.
    pub(crate) fn set_modified(&self, value: bool) {
        self.modified.store(value, Ordering::Release);
    }

    /// Whether a copy needs to be performed from a deferred source.
    pub(crate) fn needs_copy(&self) -> bool {
        self.state.lock().deferred_copy.is_some()
    }

    /// CPU memory tracking handles.
    pub(crate) fn handles(&self) -> &[RegionHandle] {
        &self.handles
    }

    // -- Deferred copy --

    /// Set the handle that must be copied from before this handle is used.
    ///
    /// # Safety
    ///
    /// `from` must point to a valid `TextureGroupHandle` that outlives this call's
    /// usage context, or be null.
    pub(crate) unsafe fn defer_copy(&self, from: *const Self) {
        self.set_modified(false);
        self.state.lock().deferred_copy = if from.is_null() { None } else { Some(from) };

        // Signal dirty to storage and overlaps.
        // TODO: Signal storage dirty when TextureGroup back-reference is available.
        let overlaps = self.overlaps.lock();
        for entry in overlaps.iter() {
            (entry.signal_dirty)();
        }
    }

    /// Get the deferred copy source, if any.
    pub(crate) fn deferred_copy(&self) -> Option<*const Self> {
        self.state.lock().deferred_copy
    }

    /// Clear the deferred copy.
    pub(crate) fn clear_deferred_copy(&self) {
        self.state.lock().deferred_copy = None;
    }

    // -- Overlap management --

    /// Check if this region overlaps with another.
    pub(crate) const fn overlaps_with(&self, offset: i32, size: i32) -> bool {
        self.offset < offset + size && offset < self.offset + self.size
    }

    /// Recalculate which views overlap this handle.
    ///
    /// `view_offsets_and_sizes` provides (offset, size, `signal_dirty_fn`) for each view.
    pub(crate) fn recalculate_overlaps(
        &self,
        view_offsets_and_sizes: &[(i32, i32, Arc<dyn Fn() + Send + Sync>)],
    ) {
        let mut overlaps = self.overlaps.lock();
        let end_offset = self.offset + self.size;

        overlaps.clear();

        for (view_offset, view_size, signal_fn) in view_offsets_and_sizes {
            if *view_offset < end_offset && self.offset < view_offset + view_size {
                let f = Arc::clone(signal_fn);
                overlaps.push(OverlapEntry {
                    signal_dirty: Box::new(move || f()),
                });
            }
        }
    }

    /// Add a single view as an overlap if its range overlaps.
    pub(crate) fn add_overlap(
        &self,
        view_offset: i32,
        view_size: i32,
        signal_dirty: Box<dyn Fn() + Send + Sync>,
    ) {
        if self.overlaps_with(view_offset, view_size) {
            self.overlaps.lock().push(OverlapEntry { signal_dirty });
        }
    }

    /// Remove overlaps matching a predicate.
    pub(crate) fn remove_overlaps_matching<F: Fn(&OverlapEntry) -> bool>(&self, pred: F) {
        self.overlaps.lock().retain(|e| !pred(e));
    }

    // -- Dirty state --

    /// Clear the action-registered flag so it will be re-registered on next modification.
    pub(crate) fn clear_action_registered(&self) {
        self.action_registered.store(0, Ordering::Release);
    }

    /// Check if any of the CPU memory tracking handles are dirty.
    pub(crate) fn check_dirty(&self) -> bool {
        self.handles
            .iter()
            .any(ryujinx_memory::tracking::RegionHandle::dirty)
    }

    /// Discard all data for this handle.
    /// Clears dirty flags and pending copies.
    pub(crate) fn discard_data(&self) {
        self.state.lock().deferred_copy = None;

        for handle in &self.handles {
            if handle.dirty() {
                handle.reprotect(false);
            }
        }
    }

    // -- Flush balance --

    /// Check if the next sync will copy into the flush buffer.
    fn next_sync_copies(&self) -> bool {
        self.flush_balance.load(Ordering::Relaxed) - FLUSH_BALANCE_WRITE_COST
            > FLUSH_BALANCE_THRESHOLD
    }

    /// Alter the flush balance. Returns true if over threshold.
    fn modify_flush_balance(&self, modifier: i32) -> bool {
        loop {
            let existing = self.flush_balance.load(Ordering::Relaxed);
            let result = (existing + modifier)
                .max(FLUSH_BALANCE_MIN)
                .min(FLUSH_BALANCE_MAX);
            if self
                .flush_balance
                .compare_exchange_weak(existing, result, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return result > FLUSH_BALANCE_THRESHOLD;
            }
        }
    }

    // -- Signal modified --

    /// Signal that this handle has been modified.
    ///
    /// Sets modified flag, notifies dependencies, and registers sync.
    ///
    /// # Safety
    ///
    /// All dependency pointers must be valid.
    pub(crate) unsafe fn signal_modified(&self, sync_number: u64) {
        if !self.modified.load(Ordering::Acquire) {
            self.set_modified(true);
        }

        // Notify copy dependencies.
        if self.has_dependencies.load(Ordering::Acquire) {
            let deps = self.dependencies.lock();
            for dep in deps.iter() {
                // SAFETY: Dependency pointers are valid per function contract.
                unsafe {
                    dep.signal_modified();
                }
            }
        }

        self.register_sync(sync_number);
    }

    /// Signal that this handle has started or stopped being modified (bind/unbind).
    ///
    /// # Safety
    ///
    /// All dependency pointers must be valid.
    pub(crate) unsafe fn signal_modifying(&self, bound: bool, sync_number: u64) {
        if !self.modified.load(Ordering::Acquire) {
            self.set_modified(true);
        }

        if self.has_dependencies.load(Ordering::Acquire) {
            let deps = self.dependencies.lock();
            for dep in deps.iter() {
                // SAFETY: Dependency pointers are valid per function contract.
                unsafe {
                    dep.signal_modified();
                }
            }
        }

        self.register_sync(sync_number);

        if bound {
            self.bind_count.fetch_add(1, Ordering::AcqRel);
        } else {
            // TODO: context.create_host_sync_if_needed(HostSyncFlags::FORCE)
            // when `sync_action_registered && self.next_sync_copies()`.
            let mut cur = self.bind_count.load(Ordering::Acquire);
            while cur > 0 {
                match self.bind_count.compare_exchange_weak(
                    cur,
                    cur - 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(next) => cur = next,
                }
            }
        }
    }

    /// Register a sync action for this handle.
    fn register_sync(&self, sync_number: u64) {
        if self.action_registered.load(Ordering::Acquire) != 0
            && self.sync_action_registered_fast.load(Ordering::Acquire)
        {
            return;
        }

        let mut state = self.state.lock();

        if !state.sync_action_registered {
            state.modified_sync = sync_number;
            // TODO: Register sync action with GpuContext when back-reference is available.
            state.sync_action_registered = true;
            self.sync_action_registered_fast
                .store(true, Ordering::Release);
        }

        if self.action_registered.swap(1, Ordering::AcqRel) == 0 {
            // TODO: _group.RegisterAction(this) when TextureGroup back-reference is available.
        }
    }

    // -- Sync --

    /// Wait for the latest sync number that the texture was written to.
    ///
    /// Returns true if the texture data can be read from the flush buffer.
    pub(crate) fn sync(&self, current_sync_number: u64, wait_fn: &dyn Fn(u64)) -> bool {
        let state = self.state.lock();

        let in_buffer = state.registered_buffer_guest_sync != u64::MAX;
        let sync = if in_buffer {
            state.registered_buffer_guest_sync
        } else {
            state.registered_sync
        };

        let diff = current_sync_number as i64 - sync as i64;

        drop(state);

        self.modify_flush_balance(FLUSH_BALANCE_INCREMENT);

        if diff > 0 {
            wait_fn(sync);

            let state = self.state.lock();
            if (state.modified_sync as i64 - sync as i64) > 0 {
                // Flush data in a previous state -- don't remove modified flag.
                return in_buffer;
            }
            drop(state);

            self.set_modified(false);

            return in_buffer;
        }

        // Data not ready yet.
        false
    }

    // -- Sync action callbacks (implements SyncActionHandler pattern) --

    /// Pre-action before sync is created.
    pub(crate) fn sync_pre_action(&self, syncpoint: bool) -> bool {
        if (syncpoint || self.next_sync_copies()) && self.modify_flush_balance(0) {
            let state = self.state.lock();
            if state.registered_buffer_sync != state.modified_sync {
                // TODO: _group.FlushIntoBuffer(this)
                // state.registered_buffer_sync = state.modified_sync;
            }
        }

        true
    }

    /// Post-action when sync number is registered.
    pub(crate) fn sync_action(&self, syncpoint: bool) -> bool {
        // TODO: _group.Storage.SignalModifiedDirty()

        let mut state = self.state.lock();

        let last_in_buffer = state.registered_buffer_sync == state.modified_sync;

        if !last_in_buffer {
            state.registered_buffer_sync = u64::MAX;
        }

        // Signal overlapping textures.
        {
            let overlaps = self.overlaps.lock();
            for entry in overlaps.iter() {
                (entry.signal_dirty)();
            }
        }

        state.registered_sync = state.modified_sync;
        state.sync_action_registered = false;
        self.sync_action_registered_fast
            .store(false, Ordering::Release);

        if self.action_registered.swap(1, Ordering::AcqRel) == 0 {
            // TODO: _group.RegisterAction(this)
        }

        if syncpoint {
            state.registered_buffer_guest_sync = state.registered_buffer_sync;
        }

        // Keep alive until syncpoint if last modification is in buffer.
        syncpoint || !last_in_buffer
    }

    // -- Copy dependency management --

    /// Create a copy dependency between this handle and another.
    ///
    /// # Safety
    ///
    /// `self_ptr` must be a valid pointer to self.
    /// `other` and `other_ptr` must be valid and outlive this call's usage context.
    pub(crate) unsafe fn create_copy_dependency(
        &self,
        self_ptr: *const Self,
        other: &Self,
        other_ptr: *const Self,
        copy_to_other: bool,
    ) {
        // Check if dependency already exists.
        if self.has_dependencies.load(Ordering::Acquire) {
            let deps = self.dependencies.lock();
            for dep in deps.iter() {
                // SAFETY: Dependency pointers valid per function contract.
                let other_dep = unsafe { &*dep.other() };
                if std::ptr::eq(other_dep.handle(), other_ptr) {
                    return;
                }
            }
        }

        // TODO: Set HasCopyDependencies on both groups.

        let mut dep = Box::new(TextureDependency::new(self_ptr));
        let mut other_dep = Box::new(TextureDependency::new(other_ptr));

        let dep_ptr: *const TextureDependency = &raw const *dep;
        let other_dep_ptr: *const TextureDependency = &raw const *other_dep;

        dep.set_other(other_dep_ptr);
        other_dep.set_other(dep_ptr);

        {
            let mut deps = self.dependencies.lock();
            deps.push(dep);
            self.has_dependencies.store(true, Ordering::Release);
        }
        {
            let mut deps = other.dependencies.lock();
            deps.push(other_dep);
            other.has_dependencies.store(true, Ordering::Release);
        }

        // Recursively create dependencies for all existing deps.
        // Clone dep lists to avoid holding lock during recursive calls.
        let self_deps: Vec<*const TextureDependency> = self
            .dependencies
            .lock()
            .iter()
            .map(|d| &raw const **d)
            .collect();

        for existing_ptr in &self_deps {
            // SAFETY: Pointers from the dep list are valid per function contract.
            let existing = unsafe { &**existing_ptr };
            let existing_other = unsafe { &*existing.other() };
            let existing_handle = unsafe { &*existing_other.handle() };
            if *existing_ptr != dep_ptr && !std::ptr::eq(existing_other.handle(), other_ptr) {
                // SAFETY: Recursive call with valid pointers.
                unsafe {
                    existing_handle.create_copy_dependency(
                        existing_other.handle(),
                        other,
                        other_ptr,
                        false,
                    );
                }
            }
        }

        let other_deps: Vec<*const TextureDependency> = other
            .dependencies
            .lock()
            .iter()
            .map(|d| &raw const **d)
            .collect();

        for existing_ptr in &other_deps {
            // SAFETY: Pointers from the dep list are valid per function contract.
            let existing = unsafe { &**existing_ptr };
            let existing_other = unsafe { &*existing.other() };
            let existing_handle = unsafe { &*existing_other.handle() };
            if *existing_ptr != other_dep_ptr && !std::ptr::eq(existing_other.handle(), self_ptr) {
                // SAFETY: Recursive call + defer_copy with valid pointers.
                unsafe {
                    existing_handle.create_copy_dependency(
                        existing_other.handle(),
                        self,
                        self_ptr,
                        false,
                    );

                    if copy_to_other && self.modified() {
                        existing_handle.defer_copy(self_ptr);
                    }
                }
            }
        }
    }

    /// Remove a dependency from this handle's dependency list.
    pub(crate) fn remove_dependency(&self, dep: *const TextureDependency) {
        let mut deps = self.dependencies.lock();
        deps.retain(|d| !std::ptr::eq(&raw const **d, dep));
        if deps.is_empty() {
            self.has_dependencies.store(false, Ordering::Release);
        }
    }

    /// Check if this handle has a dependency to a given texture group.
    ///
    /// `group_ptr` is the raw pointer to the `TextureGroup` to check.
    ///
    /// # Safety
    ///
    /// All dependency pointers must be valid.
    pub(crate) const unsafe fn has_dependency_to(&self, _group_ptr: *const ()) -> bool {
        // Faithfully ported but not yet wired (no caller): deciding whether a
        // dependency targets `group_ptr`'s group needs a handle->group
        // back-reference this port does not store yet. Reports no dependency
        // until the consumer (and that back-reference) are added.
        false
    }

    /// Synchronize dependent textures that have deferred a copy from this handle.
    ///
    /// # Safety
    ///
    /// All dependency pointers must be valid.
    pub(crate) unsafe fn synchronize_dependents(&self, self_ptr: *const Self) {
        if !self.has_dependencies.load(Ordering::Acquire) {
            return;
        }
        let deps = self.dependencies.lock();
        for dep in deps.iter() {
            // SAFETY: Dependency pointers are valid per function contract.
            let other_dep = unsafe { &*dep.other() };
            let other_handle = unsafe { &*other_dep.handle() };

            if let Some(copy_src) = other_handle.state.lock().deferred_copy {
                if std::ptr::eq(copy_src, self_ptr) {
                    // TODO: other_handle._group.Storage.SynchronizeMemory()
                }
            }
        }
    }

    /// Inherit modified flags and dependencies from another handle.
    ///
    /// # Safety
    ///
    /// `self_ptr` must be a valid pointer to self.
    /// All dependency pointers in `old` must be valid.
    pub(crate) unsafe fn inherit(
        &self,
        self_ptr: *const Self,
        old: &Self,
        old_ptr: *const Self,
        with_copies: bool,
    ) {
        if old.modified() {
            self.set_modified(true);
        }

        if with_copies {
            // Clone deps list before iterating to avoid lock issues.
            if old.has_dependencies.load(Ordering::Acquire) {
                let old_deps: Vec<*const TextureDependency> = old
                    .dependencies
                    .lock()
                    .iter()
                    .map(|d| &raw const **d)
                    .collect();

                for dep_ptr in &old_deps {
                    // SAFETY: Dependency pointers valid per function contract.
                    let dep = unsafe { &**dep_ptr };
                    let other_dep = unsafe { &*dep.other() };
                    let other_handle = unsafe { &*other_dep.handle() };

                    // SAFETY: Pointers valid per function contract.
                    unsafe {
                        self.create_copy_dependency(
                            self_ptr,
                            other_handle,
                            other_dep.handle(),
                            false,
                        );
                    }

                    if let Some(copy_src) = other_handle.state.lock().deferred_copy {
                        if std::ptr::eq(copy_src, old_ptr) {
                            other_handle.state.lock().deferred_copy = Some(self_ptr);
                        }
                    }
                }
            }

            let old_deferred = old.state.lock().deferred_copy;
            self.state.lock().deferred_copy = old_deferred;
        }
    }

    /// Dispose this handle, removing all dependencies and disposing memory tracking handles.
    ///
    /// # Safety
    ///
    /// All dependency pointers must be valid.
    pub(crate) unsafe fn dispose(&self) {
        // Remove all dependencies from their paired handles.
        if !self.has_dependencies.load(Ordering::Acquire) {
            return;
        }
        let deps = {
            let mut guard = self.dependencies.lock();
            self.has_dependencies.store(false, Ordering::Release);
            std::mem::take(&mut *guard)
        };
        for dep in &deps {
            // SAFETY: Dependency pointers valid per function contract.
            let other_dep = unsafe { &*dep.other() };
            let other_handle = unsafe { &*other_dep.handle() };
            other_handle.remove_dependency(dep.other());
        }

        // RegionHandle disposal happens via Drop in Rust.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_handle(offset: i32, size: i32) -> TextureGroupHandle {
        TextureGroupHandle::new(offset, size, 0, 0, 0, 1, Vec::new(), false)
    }

    #[test]
    fn handle_basic_properties() {
        let h = make_handle(100, 200);
        assert_eq!(h.offset(), 100);
        assert_eq!(h.size(), 200);
        assert_eq!(h.base_slice(), 0);
        assert_eq!(h.slice_count(), 1);
        assert!(!h.modified());
        assert!(!h.needs_copy());
    }

    #[test]
    fn handle_modified_flag() {
        let h = make_handle(0, 100);
        assert!(!h.modified());
        h.set_modified(true);
        assert!(h.modified());
        h.set_modified(false);
        assert!(!h.modified());
    }

    #[test]
    fn handle_overlaps_with() {
        let h = make_handle(100, 200); // [100, 300)
        assert!(h.overlaps_with(200, 50)); // [200, 250) -- inside
        assert!(h.overlaps_with(50, 100)); // [50, 150) -- overlaps start
        assert!(h.overlaps_with(250, 100)); // [250, 350) -- overlaps end
        assert!(!h.overlaps_with(300, 50)); // [300, 350) -- no overlap (adjacent)
        assert!(!h.overlaps_with(0, 100)); // [0, 100) -- no overlap (adjacent)
    }

    #[test]
    fn handle_discard_data() {
        let h = make_handle(0, 100);
        h.discard_data();
        assert!(!h.needs_copy());
    }

    #[test]
    fn handle_flush_balance_starts_zero() {
        let h = make_handle(0, 100);
        assert_eq!(h.flush_balance.load(Ordering::Relaxed), 0);
        assert!(!h.next_sync_copies());
    }

    #[test]
    fn handle_flush_balance_linear_starts_above_threshold() {
        let h = TextureGroupHandle::new(0, 100, 0, 0, 0, 1, Vec::new(), true);
        assert!(h.flush_balance.load(Ordering::Relaxed) > FLUSH_BALANCE_THRESHOLD);
        assert!(h.next_sync_copies());
    }

    #[test]
    fn handle_modify_flush_balance_clamps() {
        let h = make_handle(0, 100);
        // Decrease below min.
        for _ in 0..20 {
            h.modify_flush_balance(-10);
        }
        assert!(h.flush_balance.load(Ordering::Relaxed) >= FLUSH_BALANCE_MIN);

        // Increase above max.
        for _ in 0..20 {
            h.modify_flush_balance(100);
        }
        assert!(h.flush_balance.load(Ordering::Relaxed) <= FLUSH_BALANCE_MAX);
    }

    #[test]
    fn handle_clear_action_registered() {
        let h = make_handle(0, 100);
        h.action_registered.store(1, Ordering::Relaxed);
        h.clear_action_registered();
        assert_eq!(h.action_registered.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn handle_dependency_pair_creation() {
        let h1 = make_handle(0, 100);
        let h2 = make_handle(100, 100);
        let h1_ptr: *const TextureGroupHandle = &raw const h1;
        let h2_ptr: *const TextureGroupHandle = &raw const h2;

        unsafe {
            h1.create_copy_dependency(h1_ptr, &h2, h2_ptr, false);
        }

        assert_eq!(h1.dependencies.lock().len(), 1);
        assert_eq!(h2.dependencies.lock().len(), 1);
    }

    #[test]
    fn handle_no_duplicate_dependencies() {
        let h1 = make_handle(0, 100);
        let h2 = make_handle(100, 100);
        let h1_ptr: *const TextureGroupHandle = &raw const h1;
        let h2_ptr: *const TextureGroupHandle = &raw const h2;

        unsafe {
            h1.create_copy_dependency(h1_ptr, &h2, h2_ptr, false);
            h1.create_copy_dependency(h1_ptr, &h2, h2_ptr, false);
        }

        // Should not create duplicate.
        assert_eq!(h1.dependencies.lock().len(), 1);
        assert_eq!(h2.dependencies.lock().len(), 1);
    }

    #[test]
    fn handle_dispose_cleans_dependencies() {
        let h1 = make_handle(0, 100);
        let h2 = make_handle(100, 100);
        let h1_ptr: *const TextureGroupHandle = &raw const h1;
        let h2_ptr: *const TextureGroupHandle = &raw const h2;

        unsafe {
            h1.create_copy_dependency(h1_ptr, &h2, h2_ptr, false);
            assert_eq!(h2.dependencies.lock().len(), 1);

            h1.dispose();
            assert_eq!(h1.dependencies.lock().len(), 0);
            assert_eq!(h2.dependencies.lock().len(), 0);
        }
    }
}
