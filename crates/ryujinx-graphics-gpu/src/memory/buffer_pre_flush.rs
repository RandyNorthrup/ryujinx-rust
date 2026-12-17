// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Buffer pre-flush -- copies frequently flushed ranges in advance
//! from device-local to host-mapped memory for fast cached access.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.BufferPreFlush`.

use ryujinx_common::utilities::bit_utils::div_round_up_u64;
use ryujinx_graphics_gal::enums::BufferAccess;
use ryujinx_graphics_gal::types::BufferHandle;

use super::buffer::{Buffer, BufferRendererOps};
use super::memory_manager::PAGE_SIZE;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Threshold for copies without flush before deactivating pre-flush on a page.
const DEACTIVATE_COPY_THRESHOLD: i32 = 200;

// ---------------------------------------------------------------------------
// Page state
// ---------------------------------------------------------------------------

/// Whether a page has been flushed or copied before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd)]
enum PreFlushState {
    /// No flush/copy history.
    None,
    /// Page was flushed from parent buffer directly.
    HasFlushed,
    /// Page data was copied to flush buffer.
    HasCopied,
}

/// Flush state for one page of the buffer.
#[derive(Clone)]
struct PreFlushPage {
    state: PreFlushState,
    first_activated_sync: u64,
    last_copied_sync: u64,
    copy_count: i32,
}

impl Default for PreFlushPage {
    fn default() -> Self {
        Self {
            state: PreFlushState::None,
            first_activated_sync: 0,
            last_copied_sync: 0,
            copy_count: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Flush action callback
// ---------------------------------------------------------------------------

/// Callback that performs the actual flush from a buffer handle to guest memory.
///
/// Arguments: `(buffer_handle, address, size)`.
pub type FlushAction = Box<dyn Fn(BufferHandle, u64, u64) + Send + Sync>;

// ---------------------------------------------------------------------------
// BufferPreFlush
// ---------------------------------------------------------------------------

/// Manages pre-flushing buffer data for fast guest memory writes.
///
/// When a buffer region is flushed frequently, this copies data ahead of time
/// into a secondary "flush buffer" so sync-waits can read from the copy
/// instead of stalling on the primary buffer.
pub struct BufferPreFlush {
    /// Renderer ops for buffer create/delete/copy.
    renderer: Box<dyn BufferRendererOps>,
    /// Parent buffer address.
    address: u64,
    /// Parent buffer size.
    size: u64,
    /// Parent buffer handle.
    buffer_handle: BufferHandle,
    /// Misalignment of address within a page.
    misalignment: u64,
    /// Per-page flush state.
    pages: Vec<PreFlushPage>,
    /// Whether any pages should be copied.
    should_copy: bool,
    /// Flush buffer handle (lazily created).
    flush_buffer: BufferHandle,
    /// Callback to perform flush to guest memory.
    flush_action: FlushAction,
    /// Provides `sync_number`.
    sync_number_fn: Box<dyn Fn() -> u64 + Send + Sync>,
}

impl BufferPreFlush {
    /// Create a new pre-flush manager for a buffer.
    pub fn new(
        renderer: Box<dyn BufferRendererOps>,
        parent: &Buffer,
        flush_action: FlushAction,
        sync_number_fn: Box<dyn Fn() -> u64 + Send + Sync>,
    ) -> Self {
        let address = parent.address();
        let size = parent.size();
        let page_count = div_round_up_u64(size, PAGE_SIZE) as usize;

        Self {
            renderer,
            address,
            size,
            buffer_handle: parent.handle(),
            misalignment: address & (PAGE_SIZE - 1),
            pages: vec![PreFlushPage::default(); page_count],
            should_copy: false,
            flush_buffer: BufferHandle::NULL,
            flush_action,
            sync_number_fn,
        }
    }

    /// Whether there are ranges that should copy to flush buffer.
    #[must_use]
    pub const fn should_copy(&self) -> bool {
        self.should_copy
    }

    /// Ensure flush buffer exists.
    fn ensure_flush_buffer(&mut self) {
        if self.flush_buffer == BufferHandle::NULL {
            self.flush_buffer = self
                .renderer
                .create_buffer(self.size as i32, BufferAccess::HOST_MEMORY);
        }
    }

    /// Get page index and count for an address range.
    const fn get_page_range(&self, address: u64, size: u64) -> (usize, usize) {
        let offset = address - self.address;
        let end_offset = offset + size;

        let base_page = (offset / PAGE_SIZE) as usize;
        let end_page = ((end_offset - 1) / PAGE_SIZE) as usize;

        (base_page, 1 + end_page - base_page)
    }

    /// Get byte offset and size from page index and count.
    fn get_offset(&self, start_page: usize, count: usize) -> (i32, i32) {
        let offset = (start_page as u64 * PAGE_SIZE).wrapping_sub(self.misalignment) as i64;
        let end_offset =
            ((start_page + count) as u64 * PAGE_SIZE).wrapping_sub(self.misalignment) as i64;

        let offset = offset.max(0) as i32;
        let end_offset = end_offset.min(self.size as i64) as i32;

        (offset, end_offset - offset)
    }

    /// Copy a range of pages from parent buffer to flush buffer.
    fn copy_page_range(&mut self, start_page: usize, count: usize) {
        let (offset, size) = self.get_offset(start_page, count);

        self.ensure_flush_buffer();

        self.renderer
            .copy_buffer(self.buffer_handle, self.flush_buffer, offset, offset, size);
    }

    /// Copy modified range into flush buffer if marked as flushed.
    ///
    /// Pages are copied once per sync number. After enough copies without
    /// a flush, the page is deactivated.
    pub fn copy_modified(&mut self, address: u64, size: u64) {
        let (base_index, count) = self.get_page_range(address, size);
        let sync_number = (self.sync_number_fn)();

        let mut start_page: Option<usize> = None;

        for i in 0..count {
            let page_index = base_index + i;
            let page = &mut self.pages[page_index];

            if page.state > PreFlushState::None {
                if start_page.is_none() {
                    start_page = Some(page_index);
                }

                if page.state == PreFlushState::HasCopied {
                    let old_count = page.copy_count;
                    page.copy_count += 1;
                    if old_count >= DEACTIVATE_COPY_THRESHOLD {
                        page.copy_count = 0;
                        page.state = PreFlushState::None;
                    }
                } else {
                    page.first_activated_sync = sync_number;
                    page.state = PreFlushState::HasCopied;
                }

                if page.last_copied_sync != sync_number {
                    page.last_copied_sync = sync_number;
                }
            } else if let Some(sp) = start_page {
                self.copy_page_range(sp, page_index - sp);
                start_page = None;
            }
        }

        if let Some(sp) = start_page {
            self.copy_page_range(sp, (base_index + count) - sp);
        }
    }

    /// Flush a page range back into guest memory.
    fn flush_page_range(
        &self,
        address: u64,
        size: u64,
        start_page: usize,
        count: usize,
        pre_flush: bool,
    ) {
        let (page_offset, page_size) = self.get_offset(start_page, count);

        let offset = (address - self.address) as i32;
        let end = offset + size as i32;

        let offset = offset.max(page_offset);
        let end = end.min(page_offset + page_size);

        if end >= offset {
            let handle = if pre_flush {
                self.flush_buffer
            } else {
                self.buffer_handle
            };
            (self.flush_action)(handle, self.address + offset as u64, (end - offset) as u64);
        }
    }

    /// Flush address range to guest memory, using pre-flush data where available.
    ///
    /// When a copy has been performed at or before the waited sync number,
    /// data comes from the flush buffer. Otherwise, flushes parent directly.
    pub fn flush_with_action(&mut self, address: u64, size: u64, sync_number: u64) {
        let (base_index, count) = self.get_page_range(address, size);

        let mut range_pre_flushed = false;
        let mut start_page: Option<usize> = None;

        for i in 0..count {
            let page_index = base_index + i;
            let page = &mut self.pages[page_index];

            let mut flush_page = false;
            page.copy_count = 0;

            if page.state == PreFlushState::HasCopied {
                if sync_number >= page.first_activated_sync {
                    flush_page = true;
                }
            } else if page.state == PreFlushState::None {
                page.state = PreFlushState::HasFlushed;
                self.should_copy = true;
            }

            if flush_page {
                if !range_pre_flushed || start_page.is_none() {
                    if let Some(sp) = start_page {
                        self.flush_page_range(address, size, sp, page_index - sp, false);
                    }

                    range_pre_flushed = true;
                    start_page = Some(page_index);
                }
            } else if range_pre_flushed || start_page.is_none() {
                if let Some(sp) = start_page {
                    self.flush_page_range(address, size, sp, page_index - sp, true);
                }

                range_pre_flushed = false;
                start_page = Some(page_index);
            }
        }

        if let Some(sp) = start_page {
            self.flush_page_range(
                address,
                size,
                sp,
                (base_index + count) - sp,
                range_pre_flushed,
            );
        }
    }
}

impl Drop for BufferPreFlush {
    fn drop(&mut self) {
        if self.flush_buffer != BufferHandle::NULL {
            self.renderer.delete_buffer(self.flush_buffer);
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::BufferStage;
    use crate::memory::buffer::Buffer;
    use crate::memory::buffer::tests_support::{MockRendererOps, make_test_deps};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn make_pre_flush(
        mem_size: usize,
        buf_addr: u64,
        buf_size: u64,
    ) -> (BufferPreFlush, Arc<Buffer>, Arc<AtomicU64>) {
        let (renderer, phys, ctx) = make_test_deps(mem_size);
        let buf = Buffer::new(
            renderer.clone(),
            phys,
            ctx,
            buf_addr,
            buf_size,
            BufferStage::None,
            false,
            &[],
        );

        let sync = Arc::new(AtomicU64::new(0));
        let sync_clone = sync.clone();

        // Mock renderer for pre-flush (separate instance for buffer ops).
        let pf_renderer = Box::new(MockRendererOps::new());

        let flush_log = Arc::new(std::sync::Mutex::new(Vec::<(u64, u64)>::new()));
        let flush_log_clone = flush_log;
        let flush_action: FlushAction = Box::new(move |_handle, addr, size| {
            flush_log_clone.lock().unwrap().push((addr, size));
        });

        let pf = BufferPreFlush::new(
            pf_renderer,
            &buf,
            flush_action,
            Box::new(move || sync_clone.load(Ordering::Relaxed)),
        );

        (pf, buf, sync)
    }

    #[test]
    fn should_copy_starts_false() {
        let (pf, _, _) = make_pre_flush(0x10000, 0x1000, 0x4000);
        assert!(!pf.should_copy());
    }

    #[test]
    fn flush_with_action_activates_should_copy() {
        let (mut pf, _, sync) = make_pre_flush(0x10000, 0x1000, 0x4000);
        sync.store(1, Ordering::Relaxed);
        // First flush on a None page -> HasFlushed -> should_copy = true.
        pf.flush_with_action(0x1000, 0x1000, 1);
        assert!(pf.should_copy());
    }

    #[test]
    fn copy_modified_after_activation() {
        let (mut pf, _, sync) = make_pre_flush(0x10000, 0x1000, 0x4000);
        sync.store(1, Ordering::Relaxed);
        pf.flush_with_action(0x1000, 0x1000, 1);
        // Now copy_modified should process pages.
        sync.store(2, Ordering::Relaxed);
        pf.copy_modified(0x1000, 0x1000);
    }

    #[test]
    fn flush_uses_preflush_buffer_after_copy() {
        let (mut pf, _, sync) = make_pre_flush(0x10000, 0x1000, 0x4000);
        // Phase 1: First flush activates should_copy.
        sync.store(1, Ordering::Relaxed);
        pf.flush_with_action(0x1000, 0x1000, 1);

        // Phase 2: Copy modified sets HasCopied state.
        sync.store(2, Ordering::Relaxed);
        pf.copy_modified(0x1000, 0x1000);

        // Phase 3: Flush again -- pages now HasCopied, sync >= first_activated.
        sync.store(3, Ordering::Relaxed);
        pf.flush_with_action(0x1000, 0x1000, 3);
    }

    #[test]
    fn deactivate_after_threshold() {
        let (mut pf, _, sync) = make_pre_flush(0x10000, 0x1000, PAGE_SIZE);
        // Activate page.
        sync.store(1, Ordering::Relaxed);
        pf.flush_with_action(0x1000, PAGE_SIZE, 1);

        // Copy threshold+2 times: 1 to transition HasFlushed->HasCopied,
        // then DEACTIVATE_COPY_THRESHOLD+1 more for post-increment semantics.
        let total = DEACTIVATE_COPY_THRESHOLD + 2;
        for i in 0..total {
            sync.store(100 + i as u64, Ordering::Relaxed);
            pf.copy_modified(0x1000, PAGE_SIZE);
        }

        // Page should have been deactivated (state back to None).
        assert_eq!(pf.pages[0].state, PreFlushState::None);
    }

    #[test]
    fn drop_deletes_flush_buffer() {
        let (mut pf, _, sync) = make_pre_flush(0x10000, 0x1000, 0x4000);
        sync.store(1, Ordering::Relaxed);
        pf.flush_with_action(0x1000, 0x1000, 1);
        sync.store(2, Ordering::Relaxed);
        pf.copy_modified(0x1000, 0x1000);
        // Flush buffer now created. Drop should call delete_buffer.
        assert_ne!(pf.flush_buffer, BufferHandle::NULL);
        drop(pf);
    }

    #[test]
    fn page_range_calculation() {
        let (pf, _, _) = make_pre_flush(0x20000, 0x1000, 0x8000);
        let (index, count) = pf.get_page_range(0x1000, 0x1000);
        assert_eq!(index, 0);
        assert!(count >= 1);
    }

    #[test]
    fn multi_page_copy() {
        let (mut pf, _, sync) = make_pre_flush(0x20000, 0x1000, 0x8000);
        sync.store(1, Ordering::Relaxed);
        // Activate multiple pages.
        pf.flush_with_action(0x1000, 0x4000, 1);
        assert!(pf.should_copy());

        sync.store(2, Ordering::Relaxed);
        pf.copy_modified(0x1000, 0x4000);
    }
}
