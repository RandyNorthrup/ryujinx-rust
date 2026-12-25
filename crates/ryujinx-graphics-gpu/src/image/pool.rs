// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Generic GPU resource pool (samplers, textures).
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.Pool<T1, T2>`.

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use ryujinx_graphics_gal::Renderer;
use ryujinx_memory::tracking::MultiRegionHandle;

use crate::gpu_context::GpuContext;
use crate::memory::ResourceKind;
use crate::memory::physical_memory::PhysicalMemory;

use ryujinx_memory::tracking::RegionFlags;

/// Descriptor size in bytes (0x20 = 32).
pub const DESCRIPTOR_SIZE: u64 = 0x20;

/// Tracking granularity for GPU descriptor pools (4 KiB host page size,
/// matching C# `Pool<T1, T2>` -> `BeginGranularTracking(..., PageSize)`).
/// Using `DESCRIPTOR_SIZE` (32B) creates 128 redundant handles per 4 KiB page
/// (524,288 handles for a 16 MiB bindless pool) because OS page protection is
/// 4 KiB granular.
const POOL_TRACKING_GRANULARITY: u64 = 0x1000;

/// Shared sequence state accessed by the precise-action callback and the pool.
struct SequenceState {
    /// Current sequence number (mirrors `GpuContext.sequence_number` at sync time).
    sequence_number: AtomicI32,
    /// Modified sequence number (`sequence_number` + offset when dirty).
    modified_sequence_number: AtomicI32,
    /// Offset added to `sequence_number` on precise writes.
    modified_sequence_offset: AtomicI32,
}

/// GPU resource pool base.
///
/// Pools back sampler and texture binding by mapping integer IDs to host
/// resources. Descriptors are read from guest memory and cached; a
/// [`MultiRegionHandle`] tracks CPU-side modifications.
pub struct Pool<R: Renderer, T1, T2: Copy> {
    /// GPU context reference.
    context: Arc<GpuContext<R>>,
    /// Physical memory used to read descriptors.
    physical_memory: Arc<PhysicalMemory>,
    /// Cached items (one per descriptor slot). `None` = not yet created.
    items: Vec<Option<T1>>,
    /// Cached raw descriptors (used for change detection).
    descriptor_cache: Vec<T2>,
    /// Maximum ID value (inclusive).
    maximum_id: i32,
    /// Pool base address in guest memory.
    address: u64,
    /// Pool size in bytes.
    size: u64,
    /// Memory tracking handle.
    memory_tracking: MultiRegionHandle,
    /// Shared mutable state for the precise-action callback.
    seq: Arc<SequenceState>,
    /// Set to true by `region_modified` during synchronize.
    modified: bool,
}

impl<R: Renderer + 'static, T1, T2: Copy + Default> Pool<R, T1, T2> {
    /// Create a new pool.
    ///
    /// # Arguments
    /// * `context` - GPU context
    /// * `physical_memory` - Physical memory for descriptor reads
    /// * `address` - Base address in guest memory
    /// * `maximum_id` - Maximum descriptor ID (inclusive)
    pub fn new(
        context: Arc<GpuContext<R>>,
        physical_memory: Arc<PhysicalMemory>,
        address: u64,
        maximum_id: i32,
    ) -> Self {
        let count = (maximum_id + 1) as usize;
        let size = count as u64 * DESCRIPTOR_SIZE;

        let items = (0..count).map(|_| None).collect::<Vec<_>>();
        let descriptor_cache = vec![T2::default(); count];

        let memory_tracking = physical_memory.begin_granular_tracking(
            address,
            size,
            ResourceKind::Pool,
            RegionFlags::NONE,
            None,
            POOL_TRACKING_GRANULARITY,
        );

        let seq = Arc::new(SequenceState {
            sequence_number: AtomicI32::new(0),
            modified_sequence_number: AtomicI32::new(0),
            modified_sequence_offset: AtomicI32::new(0),
        });

        // Register precise action -- fires on CPU writes when already synced.
        let seq_cb = seq.clone();
        let ctx_cb = context.clone();
        memory_tracking.register_precise_action(
            address,
            size,
            Arc::new(move |_addr: u64, _size: u64, write: bool| -> bool {
                if write {
                    let sn = seq_cb.sequence_number.load(Ordering::Acquire);
                    if ctx_cb.sequence_number() == sn {
                        let offset = seq_cb.modified_sequence_offset.load(Ordering::Acquire);
                        let msn = seq_cb.modified_sequence_number.load(Ordering::Acquire);
                        if msn == sn + offset {
                            seq_cb
                                .modified_sequence_offset
                                .fetch_add(1, Ordering::Release);
                        }
                        // Force re-check on next use.
                        seq_cb.sequence_number.fetch_sub(1, Ordering::Release);
                    }
                }
                false
            }),
        );

        Self {
            context,
            physical_memory,
            items,
            descriptor_cache,
            maximum_id,
            address,
            size,
            memory_tracking,
            seq,
            modified: false,
        }
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// GPU context.
    pub const fn context(&self) -> &Arc<GpuContext<R>> {
        &self.context
    }

    /// Physical memory.
    pub const fn physical_memory(&self) -> &Arc<PhysicalMemory> {
        &self.physical_memory
    }

    /// Maximum descriptor ID (inclusive).
    pub const fn maximum_id(&self) -> i32 {
        self.maximum_id
    }

    /// Base address in guest memory.
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// Pool size in bytes.
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// Current sequence number.
    pub fn sequence_number(&self) -> i32 {
        self.seq.sequence_number.load(Ordering::Acquire)
    }

    /// Set the sequence number (e.g. from `GpuContext` during sync).
    pub fn set_sequence_number(&self, value: i32) {
        self.seq.sequence_number.store(value, Ordering::Release);
    }

    /// Current modified-sequence number.
    pub fn modified_sequence_number(&self) -> i32 {
        self.seq.modified_sequence_number.load(Ordering::Acquire)
    }

    // -----------------------------------------------------------------------
    // Descriptor access
    // -----------------------------------------------------------------------

    /// Read descriptor for `id` from physical memory without heap allocation
    /// or redundant read-tracking signals (the pool region is write-tracked).
    pub fn get_descriptor(&self, id: i32) -> T2 {
        self.physical_memory
            .read_struct_untracked::<T2>(self.address + id as u64 * DESCRIPTOR_SIZE)
    }

    // -----------------------------------------------------------------------
    // Item access
    // -----------------------------------------------------------------------

    /// Get cached item at `id`, or `None`.
    pub fn get_cached_item(&self, id: i32) -> Option<&T1> {
        if !self.is_valid_id(id) {
            return None;
        }
        self.items[id as usize].as_ref()
    }

    /// Get mutable cached item at `id`, or `None`.
    pub fn get_cached_item_mut(&mut self, id: i32) -> Option<&mut T1> {
        if !self.is_valid_id(id) {
            return None;
        }
        self.items[id as usize].as_mut()
    }

    /// Whether `id` is within the valid range.
    pub const fn is_valid_id(&self, id: i32) -> bool {
        (id as u32) <= self.maximum_id as u32
    }

    /// Direct slice to items (for subclass use).
    pub fn items(&self) -> &[Option<T1>] {
        &self.items
    }

    /// Mutable items slice (for subclass use).
    pub fn items_mut(&mut self) -> &mut [Option<T1>] {
        &mut self.items
    }

    /// Direct slice to descriptor cache (for subclass use).
    pub fn descriptor_cache(&self) -> &[T2] {
        &self.descriptor_cache
    }

    /// Mutable descriptor cache (for subclass use).
    pub fn descriptor_cache_mut(&mut self) -> &mut [T2] {
        &mut self.descriptor_cache
    }

    // -----------------------------------------------------------------------
    // Synchronization
    // -----------------------------------------------------------------------

    /// Synchronize host state with guest memory.
    ///
    /// Calls `invalidate_range` for every modified region detected by the
    /// tracking handle.
    pub fn synchronize_memory(&mut self, invalidate_range: &dyn Fn(&mut Self, u64, u64)) {
        self.synchronize_memory_checked(&|pool, addr, sz| {
            invalidate_range(pool, addr, sz);
            true
        });
    }

    /// Synchronize host state with guest memory, advancing
    /// `modified_sequence_number` only when at least one dirty range callback
    /// reports an actual descriptor change (`returns true`).
    pub fn synchronize_memory_checked(
        &mut self,
        invalidate_range: &dyn Fn(&mut Self, u64, u64) -> bool,
    ) {
        self.modified = false;

        // Collect modified ranges first (borrow checker).
        let ranges: std::cell::RefCell<Vec<(u64, u64)>> = std::cell::RefCell::new(Vec::new());
        let address = self.address;
        let size = self.size;

        self.memory_tracking
            .query_modified(&|m_address: u64, m_size: u64| {
                let mut addr = m_address;
                let mut sz = m_size;
                if addr < address {
                    addr = address;
                }
                let max_size = address + size - addr;
                if sz > max_size {
                    sz = max_size;
                }
                ranges.borrow_mut().push((addr, sz));
            });

        let ranges = ranges.into_inner();

        if !ranges.is_empty() {
            let mut any_changed = false;
            for (addr, sz) in ranges {
                any_changed |= invalidate_range(self, addr, sz);
            }
            if any_changed {
                self.modified = true;
                self.update_modified_sequence();
            }
        }
    }

    /// Update the modified sequence number.
    pub fn update_modified_sequence(&mut self) {
        let sn = self.seq.sequence_number.load(Ordering::Acquire);
        let offset = self.seq.modified_sequence_offset.load(Ordering::Acquire);
        self.seq
            .modified_sequence_number
            .store(sn + offset, Ordering::Release);
    }

    /// Force-advance the modified sequence number so bindless array caches
    /// observe out-of-band pool slot invalidations (e.g. GPU VA remaps).
    pub fn bump_modified_sequence(&mut self) {
        let sn = self.seq.sequence_number.load(Ordering::Acquire);
        let offset = self
            .seq
            .modified_sequence_offset
            .fetch_add(1, Ordering::AcqRel)
            + 1;
        self.seq
            .modified_sequence_number
            .store(sn + offset, Ordering::Release);
    }

    /// Check if the pool was modified since the last check.
    /// Updates `seq_number` in-place and returns `true` if modified.
    pub fn was_modified(&self, seq_number: &mut i32) -> bool {
        let msn = self.modified_sequence_number();
        if *seq_number != msn {
            *seq_number = msn;
            return true;
        }
        false
    }

    // -----------------------------------------------------------------------
    // Disposal
    // -----------------------------------------------------------------------

    /// Delete all items using the provided callback, then drop tracking.
    pub fn dispose(&mut self, delete: &dyn Fn(&mut T1)) {
        for item in &mut self.items {
            if let Some(t) = item {
                delete(t);
            }
            *item = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::gpu_context::GpuContext;
    use crate::graphics_config::GraphicsConfig;
    use ryujinx_common::configuration::DirtyHacks;

    fn make_pool(count: i32) -> Pool<MockRenderer, u64, [u8; 32]> {
        let config = GraphicsConfig::default();
        let ctx = Arc::new(GpuContext::new(MockRenderer, config, DirtyHacks::default()));
        let phys =
            Arc::new(crate::memory::physical_memory::tests::make_test_physical_memory(0x10000));
        Pool::new(ctx, phys, 0x1000, count - 1)
    }

    #[test]
    fn pool_valid_id_range() {
        let pool = make_pool(16);
        assert!(pool.is_valid_id(0));
        assert!(pool.is_valid_id(15));
        assert!(!pool.is_valid_id(16));
        assert!(!pool.is_valid_id(-1));
    }

    #[test]
    fn pool_address_and_size() {
        let pool = make_pool(8);
        assert_eq!(pool.address(), 0x1000);
        assert_eq!(pool.size(), 8 * DESCRIPTOR_SIZE);
        assert_eq!(pool.maximum_id(), 7);
    }

    #[test]
    fn pool_cached_item_empty() {
        let pool = make_pool(4);
        assert!(pool.get_cached_item(0).is_none());
        assert!(pool.get_cached_item(3).is_none());
        assert!(pool.get_cached_item(4).is_none()); // out of range
    }

    #[test]
    fn pool_was_modified_tracks_sequence() {
        let pool = make_pool(4);
        let mut cached = 0;
        // Initially matches (both 0).
        assert!(!pool.was_modified(&mut cached));
    }

    #[test]
    fn pool_dispose_clears_items() {
        let mut pool = make_pool(4);
        pool.items_mut()[0] = Some(42);
        pool.items_mut()[2] = Some(99);
        let deleted = std::cell::RefCell::new(Vec::new());
        pool.dispose(&|item| {
            deleted.borrow_mut().push(*item);
        });
        assert_eq!(*deleted.borrow(), vec![42, 99]);
        assert!(pool.items().iter().all(std::option::Option::is_none));
    }

    #[test]
    fn pool_synchronize_memory_checked_skips_bump_when_unchanged() {
        let mut pool = make_pool(4);
        pool.set_sequence_number(5);
        let before = pool.modified_sequence_number();
        pool.synchronize_memory_checked(&|_, _, _| false);
        assert_eq!(
            pool.modified_sequence_number(),
            before,
            "unchanged dirty page must not bump modified_sequence_number"
        );
        pool.memory_tracking.force_dirty(0x1000, 0x100);
        pool.synchronize_memory_checked(&|_, _, _| true);
        assert_eq!(pool.modified_sequence_number(), 5);
    }
}
