// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![allow(dead_code)]
//! A texture group represents a group of textures that belong to the same
//! storage. When views are created, this class tracks memory accesses for
//! them separately with increasing granularity.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.TextureGroup`.
//!
//! # Incomplete
//!
//! The full memory synchronization pipeline (SynchronizeMemory, FlushModified,
//! FlushIntoBuffer, FlushAction, SetData round-trips) depends on the Texture
//! type having its group reference connected. Those methods have TODO stubs.
//! The structural operations -- Initialize, EvaluateRelevantHandles,
//! RecalculateHandleRegions, view management -- are implemented.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, Ordering};

use parking_lot::Mutex;
use ryujinx_graphics_gal::{BufferHandle, Capabilities, Renderer, Target, TargetApi};
use ryujinx_memory::range::{AddressRange, MultiRange};
use ryujinx_memory::tracking::{RegionFlags, RegionHandle, ReprotectBatch};

use crate::gpu_context::GpuContext;
use crate::image::texture_compatibility;
use crate::image::{TextureInfo, TextureViewCompatibility};
use crate::memory::memory_manager::PTE_UNMAPPED;
use crate::memory::{PhysicalMemory, ResourceKind};

use super::texture::SYNC_FLAG_DIRTY;
use super::texture_group_handle::TextureGroupHandle;

/// Threshold of layers to force granular handles on array/3D textures.
const GRANULAR_LAYER_THRESHOLD: i32 = 8;

/// Size from which on the slices of a texture are tracked separately from the start,
/// so that a write to one of them does not load the others again. Smaller textures are
/// cheap to load, and their slices mostly share pages anyway.
const PER_SLICE_TRACKING_MIN_SIZE: u64 = 64 * 1024;

/// Most tracking handles that are created for the layers and levels of a texture just
/// because it is large.
const MAX_INITIAL_SLICE_HANDLES: i32 = 128;

/// Slices of the storage texture that have to be loaded from guest memory, as covered by
/// a single tracking handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DirtyTextureHandle {
    pub(crate) base_layer: i32,
    pub(crate) base_level: i32,
    pub(crate) levels: i32,
    /// Number of layers, or of depth slices at `base_level` for 3D textures.
    pub(crate) layers: i32,
    /// Byte offset of the first slice in the storage. Unlike
    /// `TextureGroupHandle::offset`, this is exact past 2 GiB.
    pub(crate) offset: u64,
    /// Number of bytes from `offset` to the end of the last slice.
    pub(crate) size: u64,
}

/// What has to be loaded from guest memory to synchronize a texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TextureSyncPlan {
    /// The host texture is up to date.
    None,
    /// All of the texture.
    Full,
    /// Only the slices of `handles`.
    Partial {
        handles: Vec<DirtyTextureHandle>,
        /// Whether slices of the storage hold GPU data that guest memory does not have,
        /// which loading all of the texture would overwrite.
        any_gpu_modified: bool,
    },
}

/// Whether single slices of a texture can be loaded from guest memory.
///
/// Depth slices may share GOB blocks, which are laid out differently for each mip level,
/// so all of them have to be converted together. OpenGL host textures only take data for
/// their first slice.
pub(crate) fn can_load_slices(info: &TextureInfo, capabilities: &Capabilities) -> bool {
    !info.is_linear
        && info.target != Target::TextureBuffer
        && info.samples() == 1
        && info.gob_blocks_in_z <= 1
        && capabilities.api != TargetApi::OpenGl
}

/// An overlapping texture group with a given view compatibility.
pub(crate) struct TextureIncompatibleOverlap<R: Renderer> {
    pub(crate) group: *const TextureGroup<R>,
    pub(crate) compatibility: TextureViewCompatibility,
}

// SAFETY: group raw pointer managed deterministically.
unsafe impl<R: Renderer> Send for TextureIncompatibleOverlap<R> {}
unsafe impl<R: Renderer> Sync for TextureIncompatibleOverlap<R> {}

/// A texture group -- manages tracking handles for a storage texture's slices.
pub struct TextureGroup<R: Renderer> {
    // -- References --
    /// The GPU context this group belongs to.
    context: Arc<GpuContext<R>>,
    /// The physical (guest) memory the storage is mapped in -- the source of
    /// the tracking handles created for each slice.
    physical_memory: Arc<PhysicalMemory>,
    /// The storage texture's info (snapshot at construction time).
    storage_info: TextureInfo,
    /// Storage texture target.
    storage_target: Target,
    /// Storage texture range (for CPU VA lookups).
    storage_range: Mutex<MultiRange>,
    /// Storage texture size in bytes.
    storage_size: u64,

    // -- Shape --
    /// Whether the storage is a 3D texture.
    is_3d: bool,
    /// Whether the storage is a buffer texture.
    is_buffer: bool,
    /// Whether the storage has layer views.
    has_layer_views: bool,
    /// Whether the storage has mip views.
    has_mip_views: bool,
    /// Layer count (slices for 2D arrays, depth for 3D).
    layers: i32,
    /// Mip level count.
    levels: i32,
    /// See [`can_load_slices`].
    can_load_slices: bool,

    // -- Tracking data --
    /// Per-slice offsets (layer * level for 2D, or depth-aware for 3D).
    all_offsets: Vec<i32>,
    /// Per-level slice sizes.
    slice_sizes: Vec<i32>,

    // -- Handles --
    handles: Mutex<Vec<TextureGroupHandle>>,
    load_needed: Mutex<Vec<bool>>,

    // -- Copy dependency flag --
    pub(crate) has_copy_dependencies: bool,

    // -- Incompatible overlaps --
    incompatible_overlaps: Mutex<Vec<TextureIncompatibleOverlap<R>>>,
    incompatible_overlaps_dirty: Mutex<bool>,
    flush_incompatible_overlaps: bool,

    // -- Flush buffer --
    flush_buffer: Mutex<BufferHandle>,
    flush_buffer_imported: bool,
    flush_buffer_invalid: Mutex<bool>,

    // -- Sequence --
    modified_sequence: AtomicI64,
    /// Fused lock-free sync flags shared with the owning [`Texture`] and its
    /// child views; bit 0 (`SYNC_FLAG_DIRTY`) is set whenever any `RegionHandle`
    /// in this group is dirtied by a CPU write or forced dirty so
    /// `Texture::synchronize_memory` fast-paths clean textures in one atomic load.
    sync_flags: Arc<AtomicU8>,
    /// See [`Self::take_reload_request`].
    reload_requested: AtomicBool,
    /// Shared flag from owning `Texture` indicating whether this storage is
    /// exposed in a direct-from-pool bindless table.
    in_direct_bindless: Arc<AtomicBool>,
}

impl<R: Renderer> TextureGroup<R> {
    /// Create a new texture group.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        storage_info: TextureInfo,
        storage_target: Target,
        storage_range: MultiRange,
        storage_size: u64,
        capabilities: &Capabilities,
        incompatible_overlaps: Vec<TextureIncompatibleOverlap<R>>,
    ) -> Self {
        Self::new_with_dirty_flag(
            context,
            physical_memory,
            storage_info,
            storage_target,
            storage_range,
            storage_size,
            capabilities,
            incompatible_overlaps,
            Arc::new(AtomicU8::new(SYNC_FLAG_DIRTY)),
            Arc::new(AtomicBool::new(false)),
        )
    }

    /// Create a new texture group sharing `sync_flags` and `in_direct_bindless`
    /// with its owning [`Texture`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_dirty_flag(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        storage_info: TextureInfo,
        storage_target: Target,
        storage_range: MultiRange,
        storage_size: u64,
        capabilities: &Capabilities,
        _incompatible_overlaps: Vec<TextureIncompatibleOverlap<R>>,
        sync_flags: Arc<AtomicU8>,
        in_direct_bindless: Arc<AtomicBool>,
    ) -> Self {
        let is_3d = storage_target == Target::Texture3D;
        let is_buffer = storage_target == Target::TextureBuffer;
        let layers = storage_info.get_slices();
        let levels = storage_info.levels;
        let flush_incompatible =
            texture_compatibility::is_format_host_incompatible(&storage_info, capabilities, false);
        let can_load_slices = can_load_slices(&storage_info, capabilities);

        Self {
            context,
            physical_memory,
            storage_info,
            storage_target,
            storage_range: Mutex::new(storage_range),
            storage_size,
            is_3d,
            is_buffer,
            has_layer_views: false,
            has_mip_views: false,
            layers,
            levels,
            can_load_slices,
            all_offsets: Vec::new(),
            slice_sizes: Vec::new(),
            handles: Mutex::new(Vec::new()),
            load_needed: Mutex::new(Vec::new()),
            has_copy_dependencies: false,
            incompatible_overlaps: Mutex::new(_incompatible_overlaps),
            incompatible_overlaps_dirty: Mutex::new(true),
            flush_incompatible_overlaps: flush_incompatible,
            flush_buffer: Mutex::new(BufferHandle::NULL),
            flush_buffer_imported: false,
            flush_buffer_invalid: Mutex::new(false),
            modified_sequence: AtomicI64::new(0),
            sync_flags,
            reload_requested: AtomicBool::new(true),
            in_direct_bindless,
        }
    }

    /// Initialize dirty regions and offsets from size info.
    pub(crate) fn initialize(
        &mut self,
        all_offsets: Vec<i32>,
        slice_sizes: Vec<i32>,
        has_layer_views: bool,
        has_mip_views: bool,
    ) {
        self.all_offsets = all_offsets;
        self.slice_sizes = slice_sizes;

        if self.storage_target.has_depth_or_layers()
            && self.storage_info.get_slices() > GRANULAR_LAYER_THRESHOLD
        {
            self.has_layer_views = true;
            self.has_mip_views = true;
        } else {
            let (by_layer, by_level) = self.initial_subdivision();
            let (lv, mv) =
                self.propagate_granularity(has_layer_views || by_layer, has_mip_views || by_level);
            self.has_layer_views = lv;
            self.has_mip_views = mv;

            // If partially mapped, fully subdivide.
            let range = self.storage_range.lock();
            for i in 0..range.count() {
                let sub = range.get_sub_range(i);
                if sub.is_unmapped() {
                    self.has_layer_views = true;
                    self.has_mip_views = true;
                    break;
                }
            }
        }

        self.recalculate_handle_regions(false);
    }

    /// Whether to track the layers and the mip levels of the storage separately even
    /// though there are no views of them, as `(layers, levels)`.
    fn initial_subdivision(&self) -> (bool, bool) {
        if !self.can_load_slices || self.storage_size < PER_SLICE_TRACKING_MIN_SIZE {
            return (false, false);
        }
        let has_levels = self.levels > 1;
        if self.is_3d || self.layers <= 1 {
            (false, has_levels)
        } else {
            let is_few = self.layers.saturating_mul(self.levels) <= MAX_INITIAL_SLICE_HANDLES;
            (true, has_levels && is_few)
        }
    }

    // -- Shape queries --

    /// Whether this group has incompatible overlaps.
    pub(crate) fn has_incompatible_overlaps(&self) -> bool {
        !self.incompatible_overlaps.lock().is_empty()
    }

    /// Whether the flush buffer is active.
    pub(crate) fn has_flush_buffer(&self) -> bool {
        *self.flush_buffer.lock() != BufferHandle::NULL
    }

    /// Modified sequence number.
    pub(crate) fn modified_sequence(&self) -> i64 {
        self.modified_sequence.load(Ordering::Acquire)
    }

    // -- 3D level range --

    /// Get the range of offsets for a given mip level of a 3D texture.
    ///
    /// Returns (`start_index`, count) into the `all_offsets` array.
    pub(crate) fn get_3d_level_range(&self, level: i32) -> (i32, i32) {
        let mut index = 0;
        let mut count = self.layers;
        let mut remaining = level;

        while remaining > 0 {
            index += count;
            count = 1.max(count >> 1);
            remaining -= 1;
        }

        (index, count)
    }

    /// Get view information for a single tracking handle.
    ///
    /// Returns (`base_layer`, `base_level`, levels, layers, `offset_index`).
    pub(crate) fn get_handle_information(&self, handle_index: i32) -> (i32, i32, i32, i32, i32) {
        let levels = if self.has_mip_views { 1 } else { self.levels };
        let layers = if self.has_layer_views { 1 } else { self.layers };

        if self.is_3d {
            if self.has_layer_views {
                // Also has mip views, or only one level.
                let index = handle_index;
                let mut base_level = 0;
                let mut level_layers = self.layers;
                let mut remaining = handle_index;

                while remaining >= level_layers {
                    remaining -= level_layers;
                    base_level += 1;
                    level_layers = 1.max(level_layers >> 1);
                }

                let base_layer = remaining;
                (base_layer, base_level, levels, layers, index)
            } else {
                let base_layer = 0;
                let base_level = handle_index;
                let (index, _) = self.get_3d_level_range(base_level);
                (base_layer, base_level, levels, layers, index)
            }
        } else {
            let base_level = if self.has_mip_views {
                handle_index % self.levels
            } else {
                0
            };
            let base_layer = if self.has_mip_views {
                handle_index / self.levels
            } else {
                handle_index
            };
            let index = base_level + base_layer * self.levels;
            (base_layer, base_level, levels, layers, index)
        }
    }

    /// Gets the layer and level for a given view index.
    pub(crate) fn get_layer_level_for_view(&self, index: i32) -> (i32, i32) {
        if self.is_3d {
            let mut base_level = 0;
            let mut level_layers = self.layers;
            let mut remaining = index;

            while remaining >= level_layers {
                remaining -= level_layers;
                base_level += 1;
                level_layers = 1.max(level_layers >> 1);
            }

            (remaining, base_level)
        } else {
            (index / self.levels, index % self.levels)
        }
    }

    /// Find the offset index for a given layer and level.
    pub(crate) fn get_offset_index(&self, layer: i32, level: i32) -> i32 {
        if self.is_3d {
            layer + self.get_3d_level_range(level).0
        } else {
            level + layer * self.levels
        }
    }

    /// Find the byte offset of a texture relative to the storage, given its
    /// first layer and first level.
    pub(crate) fn find_offset_by_layer_level(&self, first_layer: i32, first_level: i32) -> i32 {
        self.all_offsets[self.get_offset_index(first_layer, first_level) as usize]
    }

    /// Byte offset of a view relative to the storage, given its offset index.
    ///
    /// As opposed to `all_offsets`, which saturates, this is exact for array textures
    /// larger than 2 GiB.
    fn view_offset(&self, index: i32) -> u64 {
        let offset = |index: i32| u64::try_from(self.all_offsets[index as usize]).unwrap_or(0);
        if self.is_3d || index < self.levels {
            return offset(index);
        }
        let (layer, level) = self.get_layer_level_for_view(index);
        let layer_size = offset(self.levels) - offset(0);
        u64::try_from(layer).unwrap_or(0) * layer_size + offset(level)
    }

    /// Byte size of a single slice at `level`.
    fn slice_size(&self, level: i32) -> u64 {
        u64::try_from(self.slice_sizes[level as usize]).unwrap_or(0)
    }

    // -- Granularity propagation --

    /// Propagate mip/layer view flags depending on texture type.
    const fn propagate_granularity(
        &self,
        has_layer_views: bool,
        has_mip_views: bool,
    ) -> (bool, bool) {
        if self.is_3d {
            (has_layer_views, has_mip_views | has_layer_views)
        } else {
            (has_layer_views | has_mip_views, has_mip_views)
        }
    }

    // -- Handle evaluation --

    /// Evaluate the range of tracking handles which a view overlaps with.
    ///
    /// Calls `callback(base_handle, region_count, split, special_data)` for each
    /// contiguous range of handles. Can call multiple times for disjoint ranges.
    ///
    /// Returns the accumulated result from callbacks.
    pub(crate) fn evaluate_relevant_handles(
        &self,
        first_layer: i32,
        first_level: i32,
        slices: i32,
        levels: i32,
        callback: &dyn Fn(i32, i32, bool, bool) -> bool,
        special_data: bool,
    ) -> bool {
        // NOTE: this does not hold the `handles` lock across `callback`. The
        // computation below reads only immutable shape fields, and callbacks
        // (e.g. dirty/flush orchestration) need to lock `handles` themselves --
        // holding it here would deadlock the non-reentrant mutex.
        if self.is_buffer {
            return false;
        }

        let target_layer_handles = if self.has_layer_views { slices } else { 1 };
        let target_level_handles = if self.has_mip_views { levels } else { 1 };

        if self.is_3d {
            if self.has_layer_views {
                let (level_index, layer_count) = self.get_3d_level_range(first_level);
                let mut current_slices = slices;
                let mut current_levels = levels;
                let mut current_layer_count = layer_count;
                let mut current_level_index = level_index;
                let mut result = false;

                if current_levels > 1 && current_slices < self.layers {
                    // Depth slice: callback per mip.
                    while current_levels > 1 {
                        result = callback(
                            first_layer + current_level_index,
                            current_slices,
                            false,
                            special_data,
                        );
                        current_level_index += current_layer_count;
                        current_layer_count = 1.max(current_layer_count >> 1);
                        current_slices = 1.max(current_layer_count >> 1);
                        current_levels -= 1;
                    }
                } else {
                    let mut total_size = current_layer_count.min(current_slices);

                    while current_levels > 1 {
                        current_layer_count = 1.max(current_layer_count >> 1);
                        total_size += current_layer_count;
                        current_levels -= 1;
                    }

                    result = callback(
                        first_layer + current_level_index,
                        total_size,
                        false,
                        special_data,
                    );
                }
                result
            } else {
                callback(first_level, target_level_handles, false, special_data)
            }
        } else {
            let level_handles = if self.has_mip_views { self.levels } else { 1 };

            if slices > 1 && levels < self.levels {
                // Mip slice: callback per layer.
                let mut result = false;
                for i in 0..slices {
                    result = callback(
                        first_level + (first_layer + i) * level_handles,
                        target_level_handles,
                        true,
                        special_data,
                    );
                }
                result
            } else {
                callback(
                    first_level + first_layer * level_handles,
                    target_level_handles + (target_layer_handles - 1) * level_handles,
                    false,
                    special_data,
                )
            }
        }
    }

    /// Evaluate handles for the full storage texture (layer=0, level=0, all slices, all levels).
    pub(crate) fn evaluate_all_handles(
        &self,
        callback: &dyn Fn(i32, i32, bool, bool) -> bool,
        special_data: bool,
    ) -> bool {
        // Read the count, then release the lock before invoking `callback`
        // (which may lock `handles` itself).
        let count = self.handles.lock().len() as i32;
        callback(0, count, false, special_data)
    }

    // -- Dirty-tracking orchestration --
    //
    // These operate on the `RegionHandle`s owned by each `TextureGroupHandle`.
    // They are the handle-level half of the C# `TextureGroup` synchronization
    // surface (`SignalAllDirty`, `CheckDirty`); the memory-synchronizing half
    // (`SynchronizeMemory`/`FlushModified`) additionally needs the storage
    // `Texture`/`GpuContext`/`PhysicalMemory` references and is layered on once
    // the group is made generic over the renderer.

    /// Mark the texture as dirty and tell whoever keeps it synchronized. As opposed to
    /// a write to guest memory, this asks for loading all of it.
    fn signal_dirty(&self) {
        self.reload_requested.store(true, Ordering::Release);
        self.signal_written();
    }

    /// [`Self::signal_dirty`] without asking for loading all of the texture.
    fn signal_written(&self) {
        self.sync_flags.fetch_or(SYNC_FLAG_DIRTY, Ordering::Release);
        super::texture::bump_texture_dirty_gens(
            super::texture::dirty_bucket(&self.sync_flags),
            self.in_direct_bindless.load(Ordering::Acquire),
        );
    }

    /// Whether all of the texture has to be loaded again, no matter which parts of guest
    /// memory were written to. Resets that.
    pub(crate) fn take_reload_request(&self) -> bool {
        self.reload_requested.swap(false, Ordering::AcqRel)
    }

    /// Force every tracking handle in the group dirty (the storage must be
    /// fully re-read from guest memory). Mirrors C# `SignalAllDirty`.
    pub(crate) fn signal_all_dirty(&self) {
        self.signal_dirty();
        self.force_handles_dirty();
    }

    /// [`Self::signal_all_dirty`] after a write to parts of guest memory that the
    /// storage texture already took note of.
    pub(crate) fn signal_parts_dirty(&self) {
        self.signal_written();
        self.force_handles_dirty();
    }

    fn force_handles_dirty(&self) {
        for group in self.handles.lock().iter() {
            for handle in group.handles() {
                handle.force_dirty();
            }
        }
    }

    /// Clear GPU-modified flags on all tracking handles in the group.
    pub(crate) fn clear_modified_all(&self) {
        for group in self.handles.lock().iter() {
            group.set_modified(false);
        }
    }

    /// Clear GPU-modified flags on tracking handles whose guest physical
    /// regions overlap `unmap_range` and force them dirty so subsequent writes
    /// into recycled physical pages re-upload from guest memory. Mirrors C#
    /// `TextureGroup.ClearModified(MultiRange)`.
    pub(crate) fn clear_modified_range(&self, unmap_range: &MultiRange) {
        let storage_range = self.storage_range.lock();
        if !storage_range.overlaps_with(unmap_range) {
            return;
        }
        let handles = self.handles.lock();
        for group in handles.iter() {
            let mut overlaps = false;
            for handle in group.handles() {
                let h_range = MultiRange::single(handle.real_address(), handle.real_size());
                if h_range.overlaps_with(unmap_range) {
                    overlaps = true;
                    break;
                }
            }
            if overlaps {
                self.signal_dirty();
                group.set_modified(false);
                for handle in group.handles() {
                    handle.force_dirty();
                }
            }
        }
    }

    /// Whether any tracking handle in the group is currently marked GPU-modified.
    pub(crate) fn any_modified(&self) -> bool {
        self.handles
            .lock()
            .iter()
            .any(super::texture_group_handle::TextureGroupHandle::modified)
    }

    /// Register a CPU read-fault flush callback on every tracking handle in this group.
    ///
    /// Handles that are armed already keep the callback they have, so it must not
    /// matter which one of those registered over time runs. What it is going to
    /// flush has to be up to date before this is called.
    pub(crate) fn register_read_action_all(&self, action: &Arc<dyn Fn(u64, u64) + Send + Sync>) {
        let handles = self.handles.lock();
        let mut batch = ReprotectBatch::new();
        for group in handles.iter() {
            for handle in group.handles() {
                if !Self::is_armed(handle) {
                    handle.arm_action_batched(action, &mut batch);
                }
            }
        }
        batch.flush();
    }

    /// Whether the CPU cannot access the memory of `handle` without running its
    /// flush callback first, and that is not running already.
    ///
    /// Unlike `RegionHandle::has_pre_action`, this is ordered with a concurrent
    /// [`Self::clear_read_actions`]: if it returns `true`, the condition for clearing
    /// the callback is only checked after everything that happened before this call.
    fn is_armed(handle: &RegionHandle) -> bool {
        let armed = Cell::new(false);
        // The condition is only checked with a callback present, and never clears it.
        handle.clear_pre_action_if_idle(&|| {
            armed.set(true);
            false
        });
        armed.get()
    }

    /// Remove the callback of [`Self::register_read_action_all`] from every handle
    /// that is not running it, and make its memory accessible to the CPU again.
    ///
    /// `is_flushed` is checked for each of them, and has to tell whether guest memory
    /// has everything the callback would write. It must neither block nor access
    /// tracked memory.
    pub(crate) fn clear_read_actions(&self, is_flushed: &dyn Fn() -> bool) {
        let handles = self.handles.lock();
        let mut batch = ReprotectBatch::new();
        for group in handles.iter() {
            for handle in group.handles() {
                handle.clear_pre_action_if_idle_batched(is_flushed, &mut batch);
            }
        }
        batch.flush();
    }

    /// Call `write` with the guest `(start, end)` of each tracking handle, as long as
    /// the CPU cannot access that memory without a flush, and keep it that way
    /// meanwhile. Returns whether `write` was called for, and accepted, all of them.
    ///
    /// Stops at the first handle that the CPU may have accessed since its callback was
    /// registered, or whose GPU data was replaced or discarded.
    ///
    /// CPU accesses stall until `write` returns, even with the tracking lock held, so
    /// it must neither block nor access tracked memory.
    pub(crate) fn write_protected(&self, write: &dyn Fn(u64, u64) -> bool) -> bool {
        self.handles.lock().iter().all(|group| {
            group.handles().iter().all(|handle| {
                if !group.modified() || handle.dirty() || handle.unmapped() {
                    return false;
                }
                let written = Cell::new(false);
                // As in `is_armed`, this never clears the callback.
                handle.clear_pre_action_if_idle(&|| {
                    written.set(write(handle.real_address(), handle.real_end_address()));
                    false
                });
                written.get()
            })
        })
    }

    /// Reprotect the dirty CPU tracking handles of `group` into `batch`.
    fn reprotect_dirty_batched<'a>(group: &'a TextureGroupHandle, batch: &mut ReprotectBatch<'a>) {
        for handle in group.handles() {
            if handle.dirty() {
                handle.reprotect_batched(false, batch);
            }
        }
    }

    /// Reprotect all dirty CPU tracking handles in the group without uploading.
    pub(crate) fn reprotect_all(&self) {
        self.sync_flags
            .fetch_and(!SYNC_FLAG_DIRTY, Ordering::Release);
        let handles = self.handles.lock();
        let mut batch = ReprotectBatch::new();
        for group in handles.iter() {
            Self::reprotect_dirty_batched(group, &mut batch);
        }
        batch.flush();
    }

    /// Whether any tracking handle relevant to the given view range is dirty.
    /// When `consume` is set, dirty handles are reprotected (their dirty flag is
    /// cleared) as they are observed. Mirrors C# `CheckDirty`.
    pub(crate) fn check_dirty_range(
        &self,
        first_layer: i32,
        first_level: i32,
        slices: i32,
        levels: i32,
        consume: bool,
    ) -> bool {
        let dirty = std::cell::Cell::new(false);
        self.evaluate_relevant_handles(
            first_layer,
            first_level,
            slices,
            levels,
            &|base, region_count, _split, _special| {
                let handles = self.handles.lock();
                let mut batch = ReprotectBatch::new();
                for i in 0..region_count {
                    let Some(group) = handles.get((base + i) as usize) else {
                        continue;
                    };
                    for handle in group.handles() {
                        if handle.dirty() {
                            if consume {
                                handle.reprotect_batched(false, &mut batch);
                            }
                            dirty.set(true);
                        }
                    }
                }
                batch.flush();
                true
            },
            false,
        );
        dirty.get()
    }

    /// Whether any tracking handle in the whole storage is dirty (the
    /// storage-texture check; C# `CheckDirty` with `texture == Storage`). When
    /// `consume` is set, observed dirty handles are reprotected.
    pub(crate) fn check_dirty_all(&self, consume: bool) -> bool {
        if (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY) == 0 {
            return false;
        }
        let dirty = std::cell::Cell::new(false);
        self.evaluate_all_handles(
            &|base, region_count, _split, _special| {
                let handles = self.handles.lock();
                let mut batch = ReprotectBatch::new();
                for i in 0..region_count {
                    if let Some(group) = handles.get((base + i) as usize) {
                        for handle in group.handles() {
                            if handle.dirty() {
                                if consume {
                                    handle.reprotect_batched(false, &mut batch);
                                }
                                dirty.set(true);
                            }
                        }
                    }
                }
                batch.flush();
                true
            },
            false,
        );
        dirty.get()
    }

    /// Signal that a view range of the storage has been modified by the GPU:
    /// bumps the group's modified sequence and marks every relevant tracking
    /// handle modified (registering its sync). Mirrors C# `SignalModified`.
    ///
    /// (The incompatible-overlap clearing C# does first is deferred until the
    /// cross-group `ClearModified` path is ported; the overlap list is empty
    /// until `TextureCache` wires overlaps.)
    pub(crate) fn signal_modified_range(
        &self,
        first_layer: i32,
        first_level: i32,
        slices: i32,
        levels: i32,
    ) {
        self.modified_sequence
            .store(self.context.get_modified_sequence(), Ordering::Release);
        let sync_number = self.context.sync_number();
        let is_full = !self.is_buffer
            && first_layer == 0
            && first_level == 0
            && slices == self.layers
            && levels == self.levels;
        let check_dirty = if is_full {
            (self
                .sync_flags
                .fetch_and(!SYNC_FLAG_DIRTY, Ordering::AcqRel)
                & SYNC_FLAG_DIRTY)
                != 0
        } else {
            (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY) != 0
        };
        self.evaluate_relevant_handles(
            first_layer,
            first_level,
            slices,
            levels,
            &|base, region_count, _split, _special| {
                let handles = self.handles.lock();
                let mut batch = ReprotectBatch::new();
                for i in 0..region_count {
                    if let Some(group) = handles.get((base + i) as usize) {
                        if check_dirty {
                            Self::reprotect_dirty_batched(group, &mut batch);
                        }
                        // SAFETY: each handle's dependency pointers are owned by
                        // this group and remain valid for the call.
                        unsafe {
                            group.signal_modified(sync_number);
                        }
                    }
                }
                batch.flush();
                true
            },
            false,
        );
    }

    /// Signal that a view range is actively bound (or has been unbound) by the
    /// GPU. Mirrors C# `SignalModifying`.
    pub(crate) fn signal_modifying_range(
        &self,
        first_layer: i32,
        first_level: i32,
        slices: i32,
        levels: i32,
        bound: bool,
    ) {
        self.modified_sequence
            .store(self.context.get_modified_sequence(), Ordering::Release);
        let sync_number = self.context.sync_number();
        let is_full = !self.is_buffer
            && first_layer == 0
            && first_level == 0
            && slices == self.layers
            && levels == self.levels;
        let check_dirty = if is_full {
            (self
                .sync_flags
                .fetch_and(!SYNC_FLAG_DIRTY, Ordering::AcqRel)
                & SYNC_FLAG_DIRTY)
                != 0
        } else {
            (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY) != 0
        };
        self.evaluate_relevant_handles(
            first_layer,
            first_level,
            slices,
            levels,
            &|base, region_count, _split, _special| {
                let handles = self.handles.lock();
                let mut batch = ReprotectBatch::new();
                for i in 0..region_count {
                    if let Some(group) = handles.get((base + i) as usize) {
                        if check_dirty {
                            Self::reprotect_dirty_batched(group, &mut batch);
                        }
                        // SAFETY: as `signal_modified_range`.
                        unsafe {
                            group.signal_modifying(bound, sync_number);
                        }
                    }
                }
                batch.flush();
                true
            },
            false,
        );
    }

    /// Full-storage counterpart of [`Self::signal_modifying_range`] for root
    /// storage textures, avoiding `Texture::info()` and slice-range dispatch.
    pub(crate) fn signal_modifying_full(&self, bound: bool) {
        self.modified_sequence
            .store(self.context.get_modified_sequence(), Ordering::Release);
        if self.is_buffer {
            return;
        }
        let sync_number = self.context.sync_number();
        let check_dirty = (self
            .sync_flags
            .fetch_and(!SYNC_FLAG_DIRTY, Ordering::AcqRel)
            & SYNC_FLAG_DIRTY)
            != 0;
        let handles = self.handles.lock();
        let mut batch = ReprotectBatch::new();
        for group in handles.iter() {
            if check_dirty {
                Self::reprotect_dirty_batched(group, &mut batch);
            }
            // SAFETY: as `signal_modified_range`.
            unsafe {
                group.signal_modifying(bound, sync_number);
            }
        }
        batch.flush();
    }

    /// Evaluate which tracking handles in a view range need their data reloaded
    /// from guest memory -- the CPU half of C# `SynchronizeMemory`. A handle is
    /// flagged in `load_needed` when it is dirty (reprotected here), not
    /// unmapped, and the group is not GPU-modified (GPU writes take precedence
    /// over a CPU dirty flag). Returns whether any handle needs loading.
    ///
    /// The actual host upload (`SynchronizeFull`/`SynchronizePartial` ->
    /// `SetData`) is renderer-coupled and performed by the caller. Copy-dependency
    /// resolution remains TODO.
    pub(crate) fn synchronize_memory_range(
        &self,
        first_layer: i32,
        first_level: i32,
        slices: i32,
        levels: i32,
    ) -> bool {
        self.synchronize_memory_range_plan(first_layer, first_level, slices, levels)
            != TextureSyncPlan::None
    }

    /// [`Self::synchronize_memory_range`], telling which slices need loading.
    pub(crate) fn synchronize_memory_range_plan(
        &self,
        first_layer: i32,
        first_level: i32,
        slices: i32,
        levels: i32,
    ) -> TextureSyncPlan {
        let is_full =
            first_layer == 0 && first_level == 0 && slices == self.layers && levels == self.levels;
        if is_full {
            if (self
                .sync_flags
                .fetch_and(!SYNC_FLAG_DIRTY, Ordering::AcqRel)
                & SYNC_FLAG_DIRTY)
                == 0
            {
                return TextureSyncPlan::None;
            }
        } else if (self.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY) == 0 {
            return TextureSyncPlan::None;
        }
        let dirty = RefCell::new(Vec::new());
        self.evaluate_relevant_handles(
            first_layer,
            first_level,
            slices,
            levels,
            &|base, region_count, _split, _special| {
                let handles = self.handles.lock();
                let mut load_needed = self.load_needed.lock();
                for i in 0..region_count {
                    let Some(group) = handles.get((base + i) as usize) else {
                        continue;
                    };

                    let modified = group.modified();
                    let mut handle_dirty = false;
                    let mut handle_unmapped = false;

                    for handle in group.handles() {
                        if handle.dirty() {
                            handle.reprotect(false);
                            handle_dirty = true;
                        } else {
                            handle_unmapped |= handle.unmapped();
                        }
                    }

                    // A GPU-modified group prefers its own data over a CPU write.
                    if modified {
                        handle_dirty = false;
                    }

                    // TODO: copy-dependency resolution (`needs_copy`/`Copy`) is
                    // renderer-coupled and not yet implemented.
                    let needs = handle_dirty && !handle_unmapped;
                    if let Some(slot) = load_needed.get_mut((base + i) as usize) {
                        *slot = needs;
                    }
                    if needs {
                        dirty.borrow_mut().push(base + i);
                    }
                }
                true
            },
            false,
        );
        let mut dirty = dirty.into_inner();
        if dirty.is_empty() {
            return TextureSyncPlan::None;
        }
        dirty.sort_unstable();
        dirty.dedup();

        let (total_handles, any_gpu_modified) = {
            let handles = self.handles.lock();
            let any_gpu_modified = handles.iter().any(TextureGroupHandle::modified);
            (handles.len(), any_gpu_modified)
        };
        if total_handles <= 1 || (dirty.len() == total_handles && !any_gpu_modified) {
            return TextureSyncPlan::Full;
        }
        TextureSyncPlan::Partial {
            handles: dirty
                .into_iter()
                .map(|index| self.get_dirty_handle(index))
                .collect(),
            any_gpu_modified,
        }
    }

    /// Get the slices that a tracking handle covers.
    fn get_dirty_handle(&self, handle_index: i32) -> DirtyTextureHandle {
        let (base_layer, base_level, levels, layers, index) =
            self.get_handle_information(handle_index);
        let layers = if self.is_3d && !self.has_layer_views {
            self.get_3d_level_range(base_level).1
        } else {
            layers
        };
        let last_level = base_level + levels - 1;
        let last_index = self.get_offset_index(base_layer + layers - 1, last_level);
        let offset = self.view_offset(index);
        let end_offset = self.view_offset(last_index) + self.slice_size(last_level);

        DirtyTextureHandle {
            base_layer,
            base_level,
            levels,
            layers,
            offset,
            size: end_offset - offset,
        }
    }

    // -- Handle region management --

    /// Recalculate handle regions for this texture group.
    fn recalculate_handle_regions(&mut self, _range_changed: bool) {
        let new_handles = if self.is_buffer {
            Vec::new()
        } else if !(self.has_mip_views || self.has_layer_views) {
            // Single dirty region covering everything: one tracking handle per
            // mapped sub-range of the storage.
            let mut cpu_region_handles = Vec::new();
            {
                let range = self.storage_range.lock();
                for i in 0..range.count() {
                    let current = range.get_sub_range(i);
                    if current.address() != PTE_UNMAPPED {
                        cpu_region_handles
                            .push(self.generate_region_handle(current.address(), current.size()));
                    }
                }
            }
            let handle = TextureGroupHandle::new(
                0,
                self.storage_size as i32,
                0,
                0,
                0,
                self.all_offsets.len() as i32,
                cpu_region_handles,
                self.storage_info.is_linear,
            );
            vec![handle]
        } else {
            let layer_handles = if self.has_layer_views { self.layers } else { 1 };
            let level_handles = if self.has_mip_views { self.levels } else { 1 };

            if self.is_3d {
                let mut handles_list = Vec::new();
                let mut current_layer_handles = layer_handles;

                for i in 0..level_handles {
                    for j in 0..current_layer_handles {
                        let (mut view_start, views) = self.get_3d_level_range(i);
                        view_start += j;
                        let views = if self.has_layer_views { 1 } else { views };

                        handles_list.push(self.generate_handle(view_start, views));
                    }
                    current_layer_handles = 1.max(current_layer_handles >> 1);
                }

                handles_list
            } else {
                let mut handles = Vec::with_capacity((layer_handles * level_handles) as usize);

                for i in 0..layer_handles {
                    for j in 0..level_handles {
                        let view_start = j + i * self.levels;
                        let views = if self.has_mip_views { 1 } else { self.levels };

                        handles.push(self.generate_handle(view_start, views));
                    }
                }

                handles
            }
        };

        let load_needed = vec![false; new_handles.len()];

        // TODO: InheritHandles from old handles when replacing.
        // For now, just replace directly.
        *self.handles.lock() = new_handles;
        *self.load_needed.lock() = load_needed;
        self.signal_dirty();
    }

    /// Generate a `TextureGroupHandle` covering a specified range of views.
    fn generate_handle(&self, view_start: i32, views: i32) -> TextureGroupHandle {
        let view_end = view_start + views - 1;
        let (_, last_level) = self.get_layer_level_for_view(view_end);

        let offset = self.view_offset(view_start);
        let end_offset = self.view_offset(view_end) + self.slice_size(last_level);
        let size = end_offset - offset;

        // Tracking handles spanning [offset, end_offset) across the storage's
        // (possibly fragmented) sub-ranges, generated before `size` is narrowed
        // for the layer+mip-view case below (mirrors C# `GenerateHandles`).
        let region_handles = self.generate_view_region_handles(offset, end_offset);

        let (first_layer, first_level) = self.get_layer_level_for_view(view_start);

        let actual_size = if self.has_layer_views && self.has_mip_views {
            self.slice_size(first_level)
        } else {
            size
        };

        let max_size = self.storage_size.saturating_sub(offset);

        TextureGroupHandle::new(
            i32::try_from(offset).unwrap_or(i32::MAX),
            i32::try_from(actual_size.min(max_size)).unwrap_or(i32::MAX),
            first_layer,
            first_level,
            view_start,
            views,
            region_handles,
            self.storage_info.is_linear,
        )
    }

    /// Begin tracking a single CPU VA range as a texture resource, yielding the
    /// `RegionHandle` used to detect guest writes. Mirrors C# `GenerateHandle`.
    fn generate_region_handle(&self, address: u64, size: u64) -> RegionHandle {
        let handle = self.physical_memory.begin_tracking(
            address,
            size,
            ResourceKind::Texture,
            RegionFlags::NONE,
        );
        let flags = Arc::clone(&self.sync_flags);
        let db_flag = Arc::clone(&self.in_direct_bindless);
        let bucket = super::texture::dirty_bucket(&flags);
        handle.register_dirty_event(Box::new(move || {
            flags.fetch_or(SYNC_FLAG_DIRTY, Ordering::Release);
            super::texture::bump_texture_dirty_gens(bucket, db_flag.load(Ordering::Acquire));
        }));
        handle
    }

    /// Build the tracking handles spanning the byte range `[offset, end_offset)`
    /// of the storage, walking each (possibly unmapped) sub-range and clamping
    /// the slice to it. Mirrors the region-handle loop in C# `GenerateHandles`.
    fn generate_view_region_handles(&self, offset: u64, end_offset: u64) -> Vec<RegionHandle> {
        let mut result = Vec::new();
        let mut offset = offset;
        let mut end_offset = end_offset;
        let range = self.storage_range.lock();
        for i in 0..range.count() {
            let item = range.get_sub_range(i);
            let sub_range_size = item.size();
            let slice_start = offset.min(sub_range_size);
            let slice_end = end_offset.min(sub_range_size);

            if slice_start != slice_end && item.address() != PTE_UNMAPPED {
                result.push(
                    self.generate_region_handle(
                        item.address() + slice_start,
                        slice_end - slice_start,
                    ),
                );
            }

            offset -= slice_start;
            end_offset -= slice_end;

            if end_offset == 0 {
                break;
            }
        }
        result
    }

    /// Regenerate handles when the storage range has been remapped.
    pub(crate) fn range_changed(&mut self) {
        self.has_layer_views = true;
        self.has_mip_views = true;
        self.recalculate_handle_regions(true);
        // TODO: SignalAllDirty()
    }

    /// Ensure that there is a handle for each potential texture view.
    /// Required for copy dependencies to work.
    pub(crate) fn ensure_full_subdivision(&mut self) {
        if !(self.has_layer_views && self.has_mip_views) {
            self.has_layer_views = true;
            self.has_mip_views = true;
            self.recalculate_handle_regions(false);
        }
    }

    /// Called if any part of the storage texture is unmapped.
    pub(crate) fn unmapped(&self) {
        if self.flush_buffer_imported {
            *self.flush_buffer_invalid.lock() = true;
        }
    }

    /// Dispose this texture group.
    ///
    /// # Safety
    ///
    /// All handle dependency pointers must be valid.
    pub(crate) unsafe fn dispose(&self) {
        let handles = self.handles.lock();
        for handle in handles.iter() {
            // SAFETY: Dependency pointers valid per function contract.
            unsafe {
                handle.dispose();
            }
        }

        // Remove self from all incompatible overlaps.
        // TODO: Remove self from other groups' incompatible_overlaps lists.

        let fb = *self.flush_buffer.lock();
        if fb != BufferHandle::NULL {
            // TODO: context.Renderer.DeleteBuffer(fb)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_context::tests::{MockRenderer, make_test_gpu_context};
    use crate::image::FormatInfo;
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use ryujinx_graphics_gal::{DepthStencilMode, Format, SwizzleComponent};
    use ryujinx_memory::MemoryPermission;
    use ryujinx_memory::range::MemoryRange;
    use std::sync::atomic::AtomicU64;

    fn make_info_2d(width: i32, height: i32, levels: i32, layers: i32) -> TextureInfo {
        TextureInfo {
            gpu_address: 0x1000,
            width,
            height,
            depth_or_layers: layers,
            levels,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target: Target::Texture2DArray,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        }
    }

    fn make_info_3d(width: i32, height: i32, depth: i32, levels: i32) -> TextureInfo {
        let mut info = make_info_2d(width, height, levels, depth);
        info.target = Target::Texture3D;
        info
    }

    fn make_caps() -> Capabilities {
        Capabilities::default()
    }

    fn make_group_2d(layers: i32, levels: i32) -> TextureGroup<MockRenderer> {
        let info = make_info_2d(64, 64, levels, layers);
        let range = MultiRange::single(0x1000, (64 * 64 * 4 * layers) as u64);
        let caps = make_caps();
        TextureGroup::new(
            Arc::new(make_test_gpu_context()),
            Arc::new(make_test_physical_memory(0x10000)),
            info,
            Target::Texture2DArray,
            range,
            (64 * 64 * 4 * layers) as u64,
            &caps,
            Vec::new(),
        )
    }

    fn make_group_3d(depth: i32, levels: i32) -> TextureGroup<MockRenderer> {
        let info = make_info_3d(64, 64, depth, levels);
        let range = MultiRange::single(0x1000, (64 * 64 * 4 * depth) as u64);
        let caps = make_caps();
        TextureGroup::new(
            Arc::new(make_test_gpu_context()),
            Arc::new(make_test_physical_memory(0x10000)),
            info,
            Target::Texture3D,
            range,
            (64 * 64 * 4 * depth) as u64,
            &caps,
            Vec::new(),
        )
    }

    // -- 3D level range tests --

    #[test]
    fn get_3d_level_range_level0() {
        let group = make_group_3d(8, 4);
        let (index, count) = group.get_3d_level_range(0);
        assert_eq!(index, 0);
        assert_eq!(count, 8);
    }

    #[test]
    fn get_3d_level_range_level1() {
        let group = make_group_3d(8, 4);
        let (index, count) = group.get_3d_level_range(1);
        assert_eq!(index, 8); // After 8 depth slices at level 0
        assert_eq!(count, 4); // 8 >> 1 = 4
    }

    #[test]
    fn get_3d_level_range_level2() {
        let group = make_group_3d(8, 4);
        let (index, count) = group.get_3d_level_range(2);
        assert_eq!(index, 12); // 8 + 4
        assert_eq!(count, 2); // 4 >> 1 = 2
    }

    #[test]
    fn get_3d_level_range_level3() {
        let group = make_group_3d(8, 4);
        let (index, count) = group.get_3d_level_range(3);
        assert_eq!(index, 14); // 8 + 4 + 2
        assert_eq!(count, 1); // 2 >> 1 = 1
    }

    // -- Handle information tests --

    #[test]
    fn get_handle_information_2d_no_views() {
        let group = make_group_2d(4, 3);
        // Without layer/mip views: handle 0 covers all layers and levels.
        let (base_layer, base_level, levels, layers, index) = group.get_handle_information(0);
        assert_eq!(base_layer, 0);
        assert_eq!(base_level, 0);
        assert_eq!(levels, 3);
        assert_eq!(layers, 4);
        assert_eq!(index, 0);
    }

    #[test]
    fn get_handle_information_2d_with_mip_views() {
        let mut group = make_group_2d(2, 3);
        group.has_mip_views = true;
        // handle_index 0 = layer 0, level 0
        let (bl, blevel, levels, layers, idx) = group.get_handle_information(0);
        assert_eq!((bl, blevel, levels, layers, idx), (0, 0, 1, 2, 0));

        // handle_index 1 = layer 0, level 1
        let (bl, blevel, levels, layers, idx) = group.get_handle_information(1);
        assert_eq!((bl, blevel, levels, layers, idx), (0, 1, 1, 2, 1));

        // handle_index 3 = layer 1, level 0
        let (bl, blevel, levels, layers, idx) = group.get_handle_information(3);
        assert_eq!((bl, blevel, levels, layers, idx), (1, 0, 1, 2, 3));
    }

    // -- Layer/level for view tests --

    #[test]
    fn get_layer_level_for_view_2d() {
        let group = make_group_2d(4, 3);
        assert_eq!(group.get_layer_level_for_view(0), (0, 0));
        assert_eq!(group.get_layer_level_for_view(1), (0, 1));
        assert_eq!(group.get_layer_level_for_view(2), (0, 2));
        assert_eq!(group.get_layer_level_for_view(3), (1, 0));
        assert_eq!(group.get_layer_level_for_view(6), (2, 0));
    }

    #[test]
    fn get_layer_level_for_view_3d() {
        let group = make_group_3d(4, 3);
        // Level 0: indices 0-3 (4 depth slices)
        assert_eq!(group.get_layer_level_for_view(0), (0, 0));
        assert_eq!(group.get_layer_level_for_view(3), (3, 0));
        // Level 1: indices 4-5 (2 depth slices)
        assert_eq!(group.get_layer_level_for_view(4), (0, 1));
        assert_eq!(group.get_layer_level_for_view(5), (1, 1));
        // Level 2: index 6 (1 depth slice)
        assert_eq!(group.get_layer_level_for_view(6), (0, 2));
    }

    // -- Offset index tests --

    #[test]
    fn get_offset_index_2d() {
        let group = make_group_2d(4, 3);
        assert_eq!(group.get_offset_index(0, 0), 0);
        assert_eq!(group.get_offset_index(0, 2), 2);
        assert_eq!(group.get_offset_index(1, 0), 3);
        assert_eq!(group.get_offset_index(2, 1), 7);
    }

    #[test]
    fn get_offset_index_3d() {
        let group = make_group_3d(4, 3);
        // Layer 0, level 0 = index 0
        assert_eq!(group.get_offset_index(0, 0), 0);
        // Layer 2, level 0 = index 2
        assert_eq!(group.get_offset_index(2, 0), 2);
        // Layer 0, level 1 = index 4 (after 4 depth slices at level 0)
        assert_eq!(group.get_offset_index(0, 1), 4);
        // Layer 0, level 2 = index 6 (after 4 + 2 slices)
        assert_eq!(group.get_offset_index(0, 2), 6);
    }

    // -- Granularity propagation --

    #[test]
    fn propagate_granularity_2d() {
        let group = make_group_2d(4, 3);
        // For 2D: layer_views |= mip_views
        assert_eq!(group.propagate_granularity(false, true), (true, true));
        assert_eq!(group.propagate_granularity(true, false), (true, false));
        assert_eq!(group.propagate_granularity(false, false), (false, false));
    }

    #[test]
    fn propagate_granularity_3d() {
        let group = make_group_3d(4, 3);
        // For 3D: mip_views |= layer_views
        assert_eq!(group.propagate_granularity(true, false), (true, true));
        assert_eq!(group.propagate_granularity(false, true), (false, true));
        assert_eq!(group.propagate_granularity(false, false), (false, false));
    }

    // -- EvaluateRelevantHandles tests --

    #[test]
    fn evaluate_relevant_handles_full_2d() {
        let mut group = make_group_2d(2, 3);
        group.has_mip_views = true;
        group.has_layer_views = true;

        // Allocate handles so the lock doesn't panic.
        *group.handles.lock() = (0..6)
            .map(|i| TextureGroupHandle::new(i * 100, 100, 0, 0, 0, 1, Vec::new(), false))
            .collect();

        let calls = std::cell::RefCell::new(Vec::new());
        group.evaluate_relevant_handles(
            0,
            0,
            2,
            3,
            &|base, count, split, _| {
                calls.borrow_mut().push((base, count, split));
                true
            },
            false,
        );

        // Full: firstLevel + firstLayer * levelHandles = 0, count = 3 + (2-1)*3 = 6
        assert_eq!(*calls.borrow(), vec![(0, 6, false)]);
    }

    #[test]
    fn evaluate_relevant_handles_single_layer_2d() {
        let mut group = make_group_2d(4, 3);
        group.has_mip_views = true;
        group.has_layer_views = true;

        *group.handles.lock() = (0..12)
            .map(|i| TextureGroupHandle::new(i * 100, 100, 0, 0, 0, 1, Vec::new(), false))
            .collect();

        let calls = std::cell::RefCell::new(Vec::new());
        group.evaluate_relevant_handles(
            2,
            0,
            1,
            3,
            &|base, count, split, _| {
                calls.borrow_mut().push((base, count, split));
                true
            },
            false,
        );

        // Layer 2, all 3 levels: base = 0 + 2*3 = 6, count = 3
        assert_eq!(*calls.borrow(), vec![(6, 3, false)]);
    }

    // -- Dirty-tracking orchestration tests --

    #[test]
    fn signal_all_dirty_iterates_all_handles_without_panic() {
        let mut group = make_group_2d(2, 3);
        group.has_mip_views = true;
        group.has_layer_views = true;
        *group.handles.lock() = (0..6)
            .map(|i| TextureGroupHandle::new(i * 100, 100, 0, 0, 0, 1, Vec::new(), false))
            .collect();

        // No tracking RegionHandles attached yet, so this is a no-op per handle,
        // but it must traverse every group handle without panicking.
        group.signal_all_dirty();
    }

    #[test]
    fn check_dirty_range_locks_handles_without_deadlock() {
        let mut group = make_group_2d(4, 3);
        group.has_mip_views = true;
        group.has_layer_views = true;
        *group.handles.lock() = (0..12)
            .map(|i| TextureGroupHandle::new(i * 100, 100, 0, 0, 0, 1, Vec::new(), false))
            .collect();

        // `check_dirty_range` runs a callback that re-locks `handles` inside
        // `evaluate_relevant_handles`; this completing at all proves the lock is
        // no longer held across the callback. With no dirty RegionHandles it is
        // false.
        assert!(!group.check_dirty_range(2, 0, 1, 3, true));
        assert!(!group.check_dirty_range(0, 0, 4, 3, false));
    }

    #[test]
    fn initialize_single_region_creates_real_tracking_handle() {
        // 1 layer / 1 level => no layer/mip views => the single-region path.
        let mut group = make_group_2d(1, 1);
        group.initialize(vec![0], vec![64 * 64 * 4], false, false);

        let handles = group.handles.lock();
        assert_eq!(handles.len(), 1, "one group handle for the whole storage");
        // The group handle now carries a real `RegionHandle` for the mapped
        // storage range (previously this was an empty vec).
        assert_eq!(
            handles[0].handles().len(),
            1,
            "one tracking handle for the single mapped sub-range"
        );
    }

    #[test]
    fn signal_modified_range_bumps_sequence_and_marks_handles() {
        let mut group = make_group_2d(1, 1);
        group.initialize(vec![0], vec![64 * 64 * 4], false, false);

        assert!(!group.handles.lock()[0].modified(), "starts unmodified");

        group.signal_modified_range(0, 0, 1, 1);
        let seq1 = group.modified_sequence();
        assert!(
            group.handles.lock()[0].modified(),
            "the relevant handle is now marked modified"
        );

        // Each signal takes a fresh, monotonically increasing context sequence.
        group.signal_modified_range(0, 0, 1, 1);
        assert!(
            group.modified_sequence() > seq1,
            "modified sequence advances on each signal"
        );
    }

    #[test]
    fn signal_modifying_range_marks_handles_modified() {
        let mut group = make_group_2d(1, 1);
        group.initialize(vec![0], vec![64 * 64 * 4], false, false);

        group.signal_modifying_range(0, 0, 1, 1, true);
        assert!(group.handles.lock()[0].modified(), "bound: marked modified");

        // Unbinding still leaves it modified (the write happened).
        group.signal_modifying_range(0, 0, 1, 1, false);
        assert!(group.handles.lock()[0].modified());
    }

    #[test]
    fn signal_modifying_range_skips_dirty_scan_when_clean_and_clears_when_dirty() {
        let mut group = make_group_2d(1, 1);
        group.initialize(vec![0], vec![64 * 64 * 4], false, false);

        // Start clean: consume initial dirty bit and reprotect.
        group.reprotect_all();
        assert_eq!(
            group.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY,
            0
        );
        assert!(!group.check_dirty_range(0, 0, 1, 1, false));

        // Force the underlying RegionHandle dirty *without* setting SYNC_FLAG_DIRTY
        // to prove signal_modifying_range skips the per-handle dirty() RwLock scan
        // when SYNC_FLAG_DIRTY == 0 while still advancing modified_sequence and
        // marking the group handle modified.
        {
            let handles = group.handles.lock();
            handles[0].handles()[0].force_dirty();
        }
        group.signal_modifying_range(0, 0, 1, 1, true);
        let seq1 = group.modified_sequence();
        assert!(
            group.handles.lock()[0].modified(),
            "group handle must still be marked modified on clean fast-path"
        );
        assert!(
            group.handles.lock()[0].handles()[0].dirty(),
            "per-handle dirty()/reprotect scan must be skipped when SYNC_FLAG_DIRTY == 0"
        );
        group.signal_modifying_range(0, 0, 1, 1, false);
        assert!(
            group.modified_sequence() > seq1,
            "modified_sequence must advance across clean fast-path calls"
        );
        assert!(
            group.handles.lock()[0].handles()[0].dirty(),
            "unbind clean fast-path must also skip per-handle dirty() scan when SYNC_FLAG_DIRTY == 0"
        );

        // Now mark dirty properly via signal_all_dirty() (setting SYNC_FLAG_DIRTY)
        // and preserve an unrelated high flag bit to verify only SYNC_FLAG_DIRTY clears.
        const OTHER_BIT: u8 = 1 << 1;
        group.sync_flags.fetch_or(OTHER_BIT, Ordering::Release);
        group.signal_all_dirty();
        assert_ne!(
            group.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY,
            0
        );

        group.signal_modifying_range(0, 0, 1, 1, false);
        assert!(
            !group.handles.lock()[0].handles()[0].dirty(),
            "dirty handles must be reprotected when SYNC_FLAG_DIRTY != 0"
        );
        assert_eq!(
            group.sync_flags.load(Ordering::Acquire),
            OTHER_BIT,
            "full-range signal_modifying_range must clear SYNC_FLAG_DIRTY without clobbering other bits"
        );

        // Partial-range signal_modifying_range on a subdivided 2-layer texture must
        // reprotect only the targeted slice and keep SYNC_FLAG_DIRTY set for the other slice.
        let mut multi = make_group_2d(2, 1);
        let slice_bytes = 64 * 64 * 4;
        multi.initialize(vec![0, slice_bytes], vec![slice_bytes], true, false);
        multi.signal_all_dirty();
        assert!(multi.handles.lock()[0].handles()[0].dirty());
        assert!(multi.handles.lock()[1].handles()[0].dirty());

        multi.signal_modifying_range(0, 0, 1, 1, true);
        assert!(
            !multi.handles.lock()[0].handles()[0].dirty(),
            "targeted slice 0 must be reprotected"
        );
        assert!(
            multi.handles.lock()[1].handles()[0].dirty(),
            "untouched slice 1 must remain dirty"
        );
        assert_ne!(
            multi.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY,
            0,
            "partial-range signal_modifying_range must keep SYNC_FLAG_DIRTY set"
        );
    }

    #[test]
    fn synchronize_memory_range_flags_dirty_handles() {
        let mut group = make_group_2d(1, 1);
        group.initialize(vec![0], vec![64 * 64 * 4], false, false);

        // Consume any initial dirty state, leaving the storage clean.
        group.synchronize_memory_range(0, 0, 1, 1);
        assert!(
            !group.synchronize_memory_range(0, 0, 1, 1),
            "clean storage needs no load"
        );

        // A CPU write (dirty) flags a load, and reprotects so the next pass is
        // clean again.
        group.signal_all_dirty();
        assert!(
            group.synchronize_memory_range(0, 0, 1, 1),
            "dirty storage needs loading"
        );
        assert!(
            !group.synchronize_memory_range(0, 0, 1, 1),
            "reprotected after sync"
        );
    }

    #[test]
    fn dirty_orchestration_drives_real_tracking_handles() {
        let mut group = make_group_2d(1, 1);
        group.initialize(vec![0], vec![64 * 64 * 4], false, false);

        // Force the storage's tracking handle dirty, observe it, then consume it.
        group.signal_all_dirty();
        assert!(
            group.check_dirty_range(0, 0, 1, 1, false),
            "dirty after signal"
        );
        assert!(
            group.check_dirty_range(0, 0, 1, 1, true),
            "still dirty, now consumed"
        );
        assert!(
            !group.check_dirty_range(0, 0, 1, 1, false),
            "clean after consume (reprotect)"
        );
    }

    /// A group with two layers, of which the first is split across two ranges of guest
    /// memory, resulting in the tracking handles of [`SPLIT_HANDLES`].
    fn make_split_group() -> TextureGroup<MockRenderer> {
        const LAYER_SIZE: i32 = 64 * 64 * 4;
        let mut group = TextureGroup::new(
            Arc::new(make_test_gpu_context()),
            Arc::new(make_test_physical_memory(0x10000)),
            make_info_2d(64, 64, 1, 2),
            Target::Texture2DArray,
            MultiRange::new(vec![
                MemoryRange::new(0x9000, 0x1000),
                MemoryRange::new(0x1000, 0x7000),
            ]),
            (LAYER_SIZE * 2) as u64,
            &make_caps(),
            Vec::new(),
        );
        group.initialize(vec![0, LAYER_SIZE], vec![LAYER_SIZE], true, false);
        group
    }

    /// Guest `(start, end)` of the tracking handles of [`make_split_group`].
    const SPLIT_HANDLES: [(u64, u64); 3] = [(0x9000, 0xA000), (0x1000, 0x4000), (0x4000, 0x8000)];

    fn permissions(group: &TextureGroup<MockRenderer>) -> Vec<MemoryPermission> {
        let handles = group.handles.lock();
        let handles = handles.iter().flat_map(TextureGroupHandle::handles);
        handles.map(RegionHandle::required_permission).collect()
    }

    /// Have the CPU write to the page at `address`.
    fn cpu_write(group: &TextureGroup<MockRenderer>, address: u64) {
        group.physical_memory.write_tracked_resource(address, &[1]);
    }

    /// An action for `register_read_action_all`, and the number of times it ran.
    #[allow(clippy::type_complexity)]
    fn make_read_action() -> (Arc<dyn Fn(u64, u64) + Send + Sync>, Arc<AtomicU64>) {
        let count = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&count);
        let action = move |_, _| {
            counter.fetch_add(1, Ordering::Relaxed);
        };
        (Arc::new(action), count)
    }

    #[test]
    fn reprotect_all_only_write_protects_every_dirty_handle() {
        let group = make_split_group();
        group.reprotect_all();
        assert_eq!(permissions(&group), [MemoryPermission::READ; 3]);
        assert!(!group.check_dirty_all(false));

        // Clean and armed handles stay the way they are.
        let (action, _) = make_read_action();
        group.register_read_action_all(&action);
        cpu_write(&group, SPLIT_HANDLES[1].0);
        assert_eq!(
            permissions(&group),
            [
                MemoryPermission::NONE,
                MemoryPermission::READ_WRITE,
                MemoryPermission::NONE
            ]
        );
        assert_ne!(
            group.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY,
            0
        );
        group.reprotect_all();
        assert_eq!(
            permissions(&group),
            [
                MemoryPermission::NONE,
                MemoryPermission::READ,
                MemoryPermission::NONE
            ]
        );
        assert_eq!(
            group.sync_flags.load(Ordering::Acquire) & SYNC_FLAG_DIRTY,
            0
        );
        assert!(!group.check_dirty_all(false));
    }

    #[test]
    fn signal_modified_range_reprotects_every_dirty_handle_of_its_layers() {
        let group = make_split_group();
        group.reprotect_all();
        group.signal_all_dirty();
        assert_eq!(permissions(&group), [MemoryPermission::READ_WRITE; 3]);

        group.signal_modified_range(0, 0, 1, 1);
        assert_eq!(
            permissions(&group),
            [
                MemoryPermission::READ,
                MemoryPermission::READ,
                MemoryPermission::READ_WRITE
            ]
        );
        assert!(group.check_dirty_all(false), "layer 1 still is");
        group.signal_modifying_range(1, 0, 1, 1, true);
        assert_eq!(permissions(&group), [MemoryPermission::READ; 3]);
    }

    #[test]
    fn read_action_covers_every_handle_and_is_not_replaced() {
        let group = make_split_group();
        group.reprotect_all();
        let (first, first_count) = make_read_action();
        group.register_read_action_all(&first);
        assert_eq!(permissions(&group), [MemoryPermission::NONE; 3]);

        // Only the handle that was accessed takes the new action.
        cpu_write(&group, SPLIT_HANDLES[2].0);
        assert_eq!(first_count.load(Ordering::Relaxed), 1);
        group.reprotect_all();
        let (second, second_count) = make_read_action();
        group.register_read_action_all(&second);
        assert_eq!(permissions(&group), [MemoryPermission::NONE; 3]);
        for (start, _) in SPLIT_HANDLES {
            cpu_write(&group, start);
        }
        assert_eq!(first_count.load(Ordering::Relaxed), 3);
        assert_eq!(second_count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn clear_read_actions_lifts_the_protection_of_flushed_handles() {
        let group = make_split_group();
        group.reprotect_all();
        let (action, count) = make_read_action();
        group.register_read_action_all(&action);

        group.clear_read_actions(&|| false);
        assert_eq!(permissions(&group), [MemoryPermission::NONE; 3]);
        group.clear_read_actions(&|| true);
        assert_eq!(
            permissions(&group),
            [MemoryPermission::READ; 3],
            "writes are still tracked"
        );
        for (start, _) in SPLIT_HANDLES {
            cpu_write(&group, start);
        }
        assert_eq!(count.load(Ordering::Relaxed), 0);
        assert_eq!(permissions(&group), [MemoryPermission::READ_WRITE; 3]);
    }

    #[test]
    fn write_protected_stops_at_memory_the_cpu_may_have_accessed() {
        let group = make_split_group();
        group.reprotect_all();
        let written = Mutex::new(Vec::new());
        let write = |start, end| {
            written.lock().push((start, end));
            true
        };
        let (action, count) = make_read_action();
        group.register_read_action_all(&action);
        assert!(!group.write_protected(&write), "no data of the GPU");
        assert!(written.lock().is_empty());

        group.signal_modified_range(0, 0, 2, 1);
        assert!(group.write_protected(&write));
        assert_eq!(std::mem::take(&mut *written.lock()), SPLIT_HANDLES);
        assert_eq!(permissions(&group), [MemoryPermission::NONE; 3]);
        assert_eq!(count.load(Ordering::Relaxed), 0);

        assert!(!group.write_protected(&|start, end| {
            written.lock().push((start, end));
            false
        }));
        assert_eq!(std::mem::take(&mut *written.lock()), SPLIT_HANDLES[..1]);

        cpu_write(&group, SPLIT_HANDLES[1].0);
        assert!(!group.write_protected(&write));
        assert_eq!(std::mem::take(&mut *written.lock()), SPLIT_HANDLES[..1]);

        // Clean again, but the CPU may read it without a flush.
        group.reprotect_all();
        assert!(!group.write_protected(&write));
        assert_eq!(*written.lock(), SPLIT_HANDLES[..1]);
    }

    #[test]
    fn texture_group_3d_subdivided_tracks_every_z_slice_including_sparse() {
        use crate::memory::physical_memory::tests::make_test_physical_memory;
        use ryujinx_memory::range::MemoryRange;
        use std::sync::Arc;

        // 4-slice 3D texture where slices 0..2 are unmapped (sparse hole) and slices 2..4 are mapped.
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let info = TextureInfo {
            gpu_address: 0x2000_0000,
            width: 32,
            height: 32,
            depth_or_layers: 4,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target: Target::Texture3D,
            format_info: FormatInfo::DEFAULT,
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        let slice_bytes = 0x1000i32;
        let range = MultiRange::new(vec![
            MemoryRange::unmapped((slice_bytes * 2) as u64),
            MemoryRange::new(0x4000, (slice_bytes * 2) as u64),
        ]);
        let ctx = Arc::new(crate::gpu_context::tests::make_test_gpu_context());
        let mut group = TextureGroup::new(
            ctx,
            pm,
            info,
            Target::Texture3D,
            range,
            (slice_bytes * 4) as u64,
            &Capabilities::default(),
            Vec::new(),
        );
        group.initialize(
            vec![0, slice_bytes, slice_bytes * 2, slice_bytes * 3],
            vec![slice_bytes],
            false,
            false,
        );

        let handles = group.handles.lock();
        assert_eq!(handles.len(), 4);
        assert_eq!(handles[0].offset(), 0);
        assert_eq!(handles[1].offset(), slice_bytes);
        assert_eq!(handles[2].offset(), slice_bytes * 2);
        assert_eq!(handles[3].offset(), slice_bytes * 3);
        assert!(
            handles[0].handles().is_empty(),
            "slice 0 is in unmapped hole"
        );
        assert!(
            handles[1].handles().is_empty(),
            "slice 1 is in unmapped hole"
        );
        assert!(
            !handles[2].handles().is_empty(),
            "slice 2 must track mapped memory"
        );
        assert!(
            !handles[3].handles().is_empty(),
            "slice 3 must track mapped memory"
        );
        drop(handles);

        assert!(
            group.synchronize_memory_range(0, 0, 4, 1),
            "sparse 3D texture with mapped tail slices must report needs_load=true on first sync"
        );
    }

    // -- Loading single slices --

    fn make_vulkan_caps() -> Capabilities {
        Capabilities {
            api: TargetApi::Vulkan,
            ..make_caps()
        }
    }

    /// A group for a texture at `range`, without any views.
    fn make_sized_group_at(
        info: TextureInfo,
        range: MultiRange,
        capabilities: &Capabilities,
    ) -> TextureGroup<MockRenderer> {
        let size_info = info.calculate_size_info(0);
        let mut group = TextureGroup::new(
            Arc::new(make_test_gpu_context()),
            Arc::new(make_test_physical_memory(0x20_0000)),
            info,
            info.target,
            range,
            size_info.total_size_u64,
            capabilities,
            Vec::new(),
        );
        group.initialize(size_info.all_offsets, size_info.slice_sizes, false, false);
        group
    }

    fn make_sized_group(info: TextureInfo) -> TextureGroup<MockRenderer> {
        let size = info.calculate_size_info(0).total_size_u64;
        make_sized_group_at(info, MultiRange::single(0x1000, size), &make_vulkan_caps())
    }

    fn plan_all(group: &TextureGroup<MockRenderer>) -> TextureSyncPlan {
        let slices = group.storage_info.get_slices();
        group.synchronize_memory_range_plan(0, 0, slices, group.levels)
    }

    #[test]
    fn large_textures_are_tracked_by_layer_and_level_without_views() {
        let one_layer = TextureInfo {
            target: Target::Texture2D,
            ..make_info_2d(256, 256, 4, 1)
        };
        let shared_gobs = TextureInfo {
            gob_blocks_in_z: 4,
            ..make_info_3d(128, 128, 4, 2)
        };
        for (info, granularity, count) in [
            (make_info_2d(256, 256, 2, 3), (true, true), 6),
            (make_info_2d(256, 256, 1, 3), (true, false), 3),
            (one_layer, (true, true), 4),
            (make_info_2d(256, 256, 1, 1), (false, false), 1),
            (make_info_3d(128, 128, 4, 3), (false, true), 3),
            (make_info_3d(128, 128, 4, 1), (false, false), 1),
            // Never loaded in parts.
            (shared_gobs, (false, false), 1),
            // 32 KiB.
            (make_info_2d(64, 64, 1, 2), (false, false), 1),
        ] {
            let group = make_sized_group(info);
            let views = (group.has_layer_views, group.has_mip_views);
            assert_eq!(views, granularity, "{info:?}");
            assert_eq!(group.handles.lock().len(), count, "{info:?}");
        }

        let info = make_info_2d(256, 256, 2, 3);
        let range = MultiRange::single(0x1000, info.calculate_size_info(0).total_size_u64);
        let group = make_sized_group_at(info, range, &make_caps());
        assert_eq!(group.handles.lock().len(), 1, "OpenGL");

        // Levels are given up on first if there are too many slices.
        let mut group = make_sized_group(info);
        (group.layers, group.levels) = (8, 16);
        assert_eq!(group.initial_subdivision(), (true, true));
        group.layers = 9;
        assert_eq!(group.initial_subdivision(), (true, false));
    }

    #[test]
    fn slices_that_depend_on_others_cannot_be_loaded() {
        let base = make_info_2d(256, 256, 1, 2);
        let caps = make_vulkan_caps();
        assert!(can_load_slices(&base, &caps));
        assert!(can_load_slices(&make_info_3d(64, 64, 4, 1), &caps));
        assert!(!can_load_slices(&base, &make_caps()), "OpenGL");

        let with = |change: fn(&mut TextureInfo)| {
            let mut info = base;
            change(&mut info);
            info
        };
        for info in [
            with(|info| info.is_linear = true),
            with(|info| info.target = Target::TextureBuffer),
            with(|info| info.samples_in_x = 2),
            with(|info| info.gob_blocks_in_z = 2),
        ] {
            assert!(!can_load_slices(&info, &caps), "{info:?}");
        }
    }

    #[test]
    fn plan_only_has_the_slices_to_load() {
        let info = make_info_2d(256, 256, 2, 3);
        let size_info = info.calculate_size_info(0);
        let slice = |base_layer, base_level| DirtyTextureHandle {
            base_layer,
            base_level,
            levels: 1,
            layers: 1,
            offset: size_info.layer_level_offset_u64(base_layer, base_level),
            size: size_info.slice_sizes[base_level as usize] as u64,
        };
        let partial = |handles: &[_], any_gpu_modified| TextureSyncPlan::Partial {
            handles: handles.to_vec(),
            any_gpu_modified,
        };
        let write = |group: &_, slice: DirtyTextureHandle| cpu_write(group, 0x1000 + slice.offset);

        let group = make_sized_group(info);
        assert_eq!(plan_all(&group), TextureSyncPlan::Full);
        assert_eq!(plan_all(&group), TextureSyncPlan::None);
        write(&group, slice(2, 1));
        write(&group, slice(0, 0));
        assert_eq!(
            plan_all(&group),
            partial(&[slice(0, 0), slice(2, 1)], false)
        );
        assert_eq!(plan_all(&group), TextureSyncPlan::None);

        // Without the slices that the GPU wrote to, even if all others are dirty.
        group.signal_modified_range(0, 0, 1, 2);
        write(&group, slice(1, 0));
        assert_eq!(plan_all(&group), partial(&[slice(1, 0)], true));
        group.signal_all_dirty();
        let others = [slice(1, 0), slice(1, 1), slice(2, 0), slice(2, 1)];
        assert_eq!(plan_all(&group), partial(&others, true));

        // There is nothing to choose from with a single handle.
        let group = make_sized_group(make_info_2d(64, 64, 1, 2));
        assert_eq!(plan_all(&group), TextureSyncPlan::Full);
        cpu_write(&group, 0x1000);
        assert_eq!(plan_all(&group), TextureSyncPlan::Full);
        assert_eq!(plan_all(&group), TextureSyncPlan::None);
    }

    #[test]
    fn plan_has_the_depth_slices_of_dirty_levels() {
        let info = make_info_3d(128, 128, 4, 2);
        let size_info = info.calculate_size_info(0);
        let group = make_sized_group(info);
        assert_eq!(plan_all(&group), TextureSyncPlan::Full);

        let offset = size_info.layer_level_offset_u64(0, 1);
        cpu_write(&group, 0x1000 + offset);
        let expected = DirtyTextureHandle {
            base_layer: 0,
            base_level: 1,
            levels: 1,
            layers: 2,
            offset,
            size: 2 * size_info.slice_sizes[1] as u64,
        };
        let TextureSyncPlan::Partial { handles, .. } = plan_all(&group) else {
            panic!("level 0 is not dirty");
        };
        assert_eq!(handles, [expected]);
    }

    #[test]
    fn plan_has_exact_offsets_past_2_gib() {
        let info = make_info_2d(16384, 16384, 2, 4);
        let size_info = info.calculate_size_info(0);
        let offset = size_info.layer_level_offset_u64(3, 1);
        assert!(offset > 3 << 30);
        // Only the start of the last slice is mapped.
        let mapped_size = 0x1_0000;
        let rest = size_info.total_size_u64 - offset - mapped_size;
        let range = MultiRange::new(vec![
            MemoryRange::new(PTE_UNMAPPED, offset),
            MemoryRange::new(0x1000, mapped_size),
            MemoryRange::new(PTE_UNMAPPED, rest),
        ]);
        let group = make_sized_group_at(info, range, &make_vulkan_caps());
        let handles = group.handles.lock();
        let is_mapped = |handle: &TextureGroupHandle| !handle.handles().is_empty();
        assert_eq!(handles.len(), 8);
        assert_eq!(handles.iter().position(is_mapped), Some(7));
        drop(handles);

        let expected = TextureSyncPlan::Partial {
            handles: vec![DirtyTextureHandle {
                base_layer: 3,
                base_level: 1,
                levels: 1,
                layers: 1,
                offset,
                size: 256 << 20,
            }],
            any_gpu_modified: false,
        };
        assert_eq!(plan_all(&group), expected);
        assert_eq!(plan_all(&group), TextureSyncPlan::None);
        cpu_write(&group, 0x1000);
        assert_eq!(plan_all(&group), expected);
    }
}
