// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Multi-range buffer -- virtual buffer backed by multiple physical buffers.
//!
//! Used for sparse buffer mappings where a single GPU VA range maps to
//! non-contiguous physical memory regions.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.MultiRangeBuffer`.

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use parking_lot::RwLock;
use ryujinx_graphics_gal::types::{BufferHandle, BufferRange};
use ryujinx_memory::range::{AddressRange, MultiRange};

use super::buffer::{Buffer, BufferRendererOps, VirtualBufferDependency};
use super::buffer_modified_range_list::BufferModifiedRangeList;

/// Next unique ID for virtual buffer identity.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Physical buffer dependency -- tracks which physical buffer backs a range.
struct PhysicalDependency {
    /// Physical buffer.
    buffer: Arc<Buffer>,
    /// Offset of the range inside the physical buffer.
    physical_offset: u64,
    /// Offset of the range inside the virtual buffer.
    virtual_offset: u64,
    /// Size of the range in bytes.
    size: u64,
}

/// Virtual buffer backed by one or more physical buffers.
///
/// When the host doesn't support sparse buffer mappings, this type provides
/// a single host buffer that aggregates data from multiple physical ranges.
pub struct MultiRangeBuffer {
    /// Unique ID for this buffer instance.
    id: u64,
    /// Host buffer handle.
    handle: BufferHandle,
    /// GPU virtual address range this buffer covers.
    range: MultiRange,
    /// Modification sequence number for ordering copy-back operations.
    modification_sequence_number: AtomicI32,
    /// Physical buffer dependencies.
    dependencies: RwLock<Vec<PhysicalDependency>>,
    /// Modified range tracking (only when host lacks sparse support).
    modified_ranges: RwLock<Option<BufferModifiedRangeList>>,
    /// Renderer ops for buffer deletion.
    renderer: Arc<dyn BufferRendererOps>,
    /// Monotonic LRU access stamp updated on every cache hit.
    last_use_seq: AtomicU64,
    /// Whether this virtual buffer is backed by native host sparse memory
    /// bindings (aliased directly to physical buffers) rather than a stitched
    /// copy buffer that requires explicit two-way copy synchronization.
    is_sparse: bool,
}

impl MultiRangeBuffer {
    /// Create a new multi-range buffer with a simple host buffer.
    pub fn new(renderer: Arc<dyn BufferRendererOps>, range: MultiRange) -> Arc<Self> {
        let size = range.total_size() as i32;
        let handle =
            renderer.create_buffer(size, ryujinx_graphics_gal::enums::BufferAccess::DEFAULT);
        Arc::new(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            handle,
            range,
            modification_sequence_number: AtomicI32::new(0),
            dependencies: RwLock::new(Vec::new()),
            modified_ranges: RwLock::new(None),
            renderer,
            last_use_seq: AtomicU64::new(0),
            is_sparse: false,
        })
    }

    /// Create a new multi-range buffer backed by sparse storage ranges.
    pub fn new_sparse(
        renderer: Arc<dyn BufferRendererOps>,
        range: MultiRange,
        storages: &[BufferRange],
    ) -> Arc<Self> {
        let handle = renderer.create_buffer_sparse(storages);
        Arc::new(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            handle,
            range,
            modification_sequence_number: AtomicI32::new(0),
            dependencies: RwLock::new(Vec::new()),
            modified_ranges: RwLock::new(None),
            renderer,
            last_use_seq: AtomicU64::new(0),
            is_sparse: true,
        })
    }

    /// Whether this virtual buffer uses native host sparse bindings.
    #[inline]
    #[must_use]
    pub const fn is_sparse(&self) -> bool {
        self.is_sparse
    }

    /// Update this virtual buffer's LRU access timestamp.
    #[inline]
    pub fn touch(&self, seq: u64) {
        self.last_use_seq.store(seq, Ordering::Relaxed);
    }

    /// Last LRU access timestamp.
    #[inline]
    #[must_use]
    pub fn last_use_seq(&self) -> u64 {
        self.last_use_seq.load(Ordering::Relaxed)
    }

    /// Flushes any GPU-modified regions in this virtual buffer back into its
    /// underlying physical buffers before eviction.
    pub fn flush_to_physical_dependencies(&self) {
        if self.modified_ranges.read().is_none() {
            return;
        }
        let bufs: Vec<Arc<Buffer>> = self
            .dependencies
            .read()
            .iter()
            .map(|d| Arc::clone(&d.buffer))
            .collect();
        for buf in bufs {
            buf.copy_from_dependant_virtual_buffers();
        }
    }

    /// Host buffer handle.
    pub const fn handle(&self) -> BufferHandle {
        self.handle
    }

    /// Multi-range this buffer covers.
    pub const fn range(&self) -> &MultiRange {
        &self.range
    }

    /// Modification sequence number.
    pub fn modification_sequence_number(&self) -> i32 {
        self.modification_sequence_number.load(Ordering::Acquire)
    }

    /// Unique identity for this buffer.
    pub const fn buffer_id(&self) -> u64 {
        self.id
    }

    /// Get a sub-range of this buffer for binding.
    pub fn get_range(&self, range: &MultiRange, write: bool) -> BufferRange {
        let offset = self.range.find_offset(range);
        BufferRange::with_write(self.handle, offset, range.total_size() as i32, write)
    }

    /// Remove all physical buffer dependencies.
    pub fn clear_physical_dependencies(self: &Arc<Self>) {
        let mut deps = self.dependencies.write();
        for dep in deps.drain(..) {
            dep.buffer.remove_virtual_dependency(self.id);
        }
    }

    /// Add a physical buffer dependency.
    ///
    /// Records that `buffer` backs the range at `range_address` and maps to
    /// `dst_offset` in this virtual buffer.
    pub fn add_physical_dependency(
        self: &Arc<Self>,
        buffer: Arc<Buffer>,
        range_address: u64,
        dst_offset: u64,
        range_size: u64,
    ) {
        let physical_offset = range_address - buffer.address();
        buffer.add_virtual_dependency(self.clone());
        self.dependencies.write().push(PhysicalDependency {
            buffer,
            physical_offset,
            virtual_offset: dst_offset,
            size: range_size,
        });
    }

    /// Try to get the physical range corresponding to a physical buffer.
    ///
    /// Returns `Some((physical_offset, virtual_offset, size))` for the first
    /// matching dependency with `virtual_offset >= minimum_virt_offset`.
    pub fn try_get_physical_offset(
        &self,
        buffer: &Buffer,
        minimum_virt_offset: u64,
    ) -> Option<(u64, u64, u64)> {
        let deps = self.dependencies.read();
        for dep in deps.iter() {
            if std::ptr::eq(dep.buffer.as_ref(), buffer)
                && dep.virtual_offset >= minimum_virt_offset
            {
                return Some((dep.physical_offset, dep.virtual_offset, dep.size));
            }
        }
        None
    }

    /// Add a modified region to this virtual buffer.
    ///
    /// Used when the host doesn't support sparse buffers and modifications
    /// must be tracked on the virtual buffer.
    pub fn add_modified_region(
        &self,
        range: &MultiRange,
        modified_sequence_number: i32,
        flush_action: super::buffer_migration::BufferFlushAction,
        sync_number_fn: Box<dyn Fn() -> u64 + Send + Sync>,
    ) {
        let mut mr = self.modified_ranges.write();
        let ranges =
            mr.get_or_insert_with(|| BufferModifiedRangeList::new(flush_action, sync_number_fn));

        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            ranges.signal_modified(sub.address(), sub.size());
        }

        self.modification_sequence_number
            .store(modified_sequence_number, Ordering::Release);
        drop(mr);

        // Notify every underlying physical buffer whose range overlaps the
        // modified virtual sub-ranges so single-range fast paths detect
        // pending virtual GPU writes in O(1) without locking `virtual_dependencies`.
        let deps = self.dependencies.read();
        for dep in deps.iter() {
            let dep_start = dep.buffer.address().saturating_add(dep.physical_offset);
            let dep_end = dep_start.saturating_add(dep.size);
            let mut overlaps = false;
            for i in 0..range.count() {
                let sub = range.get_sub_range(i);
                let sub_start = sub.address();
                let sub_end = sub_start.saturating_add(sub.size());
                if sub_start < dep_end && dep_start < sub_end {
                    overlaps = true;
                    break;
                }
            }
            if overlaps {
                dep.buffer.note_pending_virtual_write();
            }
        }
    }

    /// Consume modified regions overlapping a buffer's range.
    pub fn consume_modified_region_buffer(&self, buffer: &Buffer, action: &dyn Fn(u64, u64)) {
        self.consume_modified_region(buffer.address(), buffer.size(), action);
    }

    /// Consume modified regions overlapping an address range.
    pub fn consume_modified_region(&self, address: u64, size: u64, action: &dyn Fn(u64, u64)) {
        let mr = self.modified_ranges.read();
        if let Some(ref ranges) = *mr {
            ranges.get_ranges(address, size, action);
            ranges.clear(address, size);
        }
    }

    /// Get buffer data from the host.
    pub fn get_data(&self, offset: i32, size: i32) -> Vec<u8> {
        self.renderer.get_buffer_data(self.handle, offset, size)
    }

    /// Dispose this buffer, removing all dependencies and deleting the host buffer.
    pub fn dispose(self: &Arc<Self>) {
        let mut deps = self.dependencies.write();
        for dep in deps.drain(..) {
            dep.buffer.remove_virtual_dependency(self.id);
        }
        self.renderer.delete_buffer(self.handle);
    }
}

impl VirtualBufferDependency for MultiRangeBuffer {
    fn id(&self) -> u64 {
        self.id
    }

    fn modification_sequence_number(&self) -> i32 {
        self.modification_sequence_number.load(Ordering::Acquire)
    }

    fn has_modified_region(&self, address: u64, size: u64) -> bool {
        self.modified_ranges
            .read()
            .as_ref()
            .is_some_and(|ranges| ranges.has_range(address, size))
    }

    fn consume_modified_region(&self, address: u64, size: u64, action: &dyn Fn(u64, u64)) {
        Self::consume_modified_region(self, address, size, action);
    }

    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn physical_dependencies_for(&self, buffer: &Buffer) -> Vec<(u64, u64, u64)> {
        let deps = self.dependencies.read();
        deps.iter()
            .filter(|dep| std::ptr::eq(dep.buffer.as_ref(), buffer))
            .map(|dep| (dep.physical_offset, dep.virtual_offset, dep.size))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::buffer::tests_support::{make_test_buffer, make_test_deps};
    use ryujinx_memory::range::MemoryRange;

    fn make_renderer() -> Arc<dyn BufferRendererOps> {
        let (renderer, _, _) = make_test_deps(0x10000);
        renderer
    }

    fn make_buffer(address: u64, size: u64) -> Arc<Buffer> {
        let (buf, _, _) = make_test_buffer(address, size);
        buf
    }

    #[test]
    fn create_simple_buffer() {
        let renderer = make_renderer();
        let range = MultiRange::single(0x1000, 0x2000);
        let buf = MultiRangeBuffer::new(renderer, range);
        assert_ne!(buf.handle(), BufferHandle::NULL);
        assert_eq!(buf.range().total_size(), 0x2000);
    }

    #[test]
    fn create_sparse_buffer() {
        let renderer = make_renderer();
        let range = MultiRange::new(vec![
            MemoryRange::new(0x1000, 0x1000),
            MemoryRange::new(0x3000, 0x1000),
        ]);
        let storages = vec![
            BufferRange::new(BufferHandle::from_raw(1), 0, 0x1000),
            BufferRange::new(BufferHandle::from_raw(2), 0, 0x1000),
        ];
        let buf = MultiRangeBuffer::new_sparse(renderer, range, &storages);
        assert_ne!(buf.handle(), BufferHandle::NULL);
    }

    #[test]
    fn get_range_returns_correct_offset() {
        let renderer = make_renderer();
        let range = MultiRange::single(0x1000, 0x4000);
        let buf = MultiRangeBuffer::new(renderer, range);

        let sub = MultiRange::single(0x2000, 0x1000);
        let br = buf.get_range(&sub, false);
        assert_eq!(br.offset, 0x1000); // 0x2000 - 0x1000
        assert_eq!(br.size, 0x1000);
    }

    #[test]
    fn physical_dependency_add_and_lookup() {
        let buffer = make_buffer(0x1000, 0x2000);
        let renderer = make_renderer();

        let range = MultiRange::single(0x1000, 0x4000);
        let vbuf = MultiRangeBuffer::new(renderer, range);

        vbuf.add_physical_dependency(buffer.clone(), 0x1000, 0x0, 0x2000);

        let result = vbuf.try_get_physical_offset(&buffer, 0);
        assert!(result.is_some());
        let (phys_off, virt_off, sz) = result.unwrap();
        assert_eq!(phys_off, 0); // 0x1000 - buffer.address() (0x1000)
        assert_eq!(virt_off, 0);
        assert_eq!(sz, 0x2000);

        // Buffer should now have a virtual dependency.
        assert!(buffer.has_virtual_dependencies());
    }

    #[test]
    fn clear_physical_dependencies() {
        let buffer = make_buffer(0x1000, 0x2000);
        let renderer = make_renderer();

        let range = MultiRange::single(0x1000, 0x4000);
        let vbuf = MultiRangeBuffer::new(renderer, range);

        vbuf.add_physical_dependency(buffer.clone(), 0x1000, 0x0, 0x2000);
        assert!(buffer.has_virtual_dependencies());

        vbuf.clear_physical_dependencies();
        assert!(!buffer.has_virtual_dependencies());
    }

    #[test]
    fn dispose_cleans_up() {
        let buffer = make_buffer(0x1000, 0x2000);
        let renderer = make_renderer();

        let range = MultiRange::single(0x1000, 0x4000);
        let vbuf = MultiRangeBuffer::new(renderer, range);

        vbuf.add_physical_dependency(buffer.clone(), 0x1000, 0x0, 0x2000);
        vbuf.dispose();
        assert!(!buffer.has_virtual_dependencies());
    }

    #[test]
    fn unique_ids() {
        let renderer = make_renderer();
        let a = MultiRangeBuffer::new(renderer.clone(), MultiRange::single(0, 0x100));
        let b = MultiRangeBuffer::new(renderer, MultiRange::single(0, 0x100));
        assert_ne!(a.buffer_id(), b.buffer_id());
    }

    #[test]
    fn try_get_physical_offset_minimum_virt_offset() {
        let buffer = make_buffer(0x1000, 0x4000);
        let renderer = make_renderer();

        let range = MultiRange::single(0x1000, 0x8000);
        let vbuf = MultiRangeBuffer::new(renderer, range);

        // Two deps at different virtual offsets.
        vbuf.add_physical_dependency(buffer.clone(), 0x1000, 0x0, 0x1000);
        vbuf.add_physical_dependency(buffer.clone(), 0x2000, 0x2000, 0x1000);

        // With min_virt_offset = 0x1000, should skip first dep.
        let result = vbuf.try_get_physical_offset(&buffer, 0x1000);
        assert!(result.is_some());
        let (_, virt_off, _) = result.unwrap();
        assert_eq!(virt_off, 0x2000);
    }
}
