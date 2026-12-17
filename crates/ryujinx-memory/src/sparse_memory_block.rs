// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sparse memory block with lazy page initialization.
//!
//! Corresponds to C# `Ryujinx.Memory.SparseMemoryBlock`.

use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::enums::MemoryAllocationFlags;
use crate::errors::MemoryResult;
use crate::memory_block::MemoryBlock;

/// Granularity at which backing memory is allocated (128 KiB).
const MAP_GRANULARITY: usize = 1 << 17;

/// Callback used to initialize freshly-committed pages.
pub type PageInitFn = Box<dyn Fn(&mut [u8]) + Send + Sync>;

/// A memory block that lazily commits and initializes pages on first access.
///
/// The entire virtual range is reserved up front, but physical pages are
/// only committed when [`SparseMemoryBlock::ensure_mapped`] is called.
///
/// Corresponds to C# `SparseMemoryBlock`.
pub struct SparseMemoryBlock {
    page_init: PageInitFn,
    page_size: usize,
    /// The reserved virtual address block.
    reserved_block: MemoryBlock,
    /// Committed sub-blocks (each `MAP_GRANULARITY` bytes).
    mapped_blocks: Mutex<MappedState>,
    /// Bitmap tracking which pages have been committed. Each bit = one page.
    mapped_bitmap: Vec<AtomicU64>,
}

struct MappedState {
    /// Currently active sub-block for committing pages, or `None` if none yet.
    current_block: Option<MemoryBlock>,
    /// Offset within the current sub-block for the next page commit.
    current_usage: usize,
    /// Historical blocks kept alive (so their memory stays valid).
    prior_blocks: Vec<MemoryBlock>,
}

// SAFETY: All interior mutation is protected by Mutex or atomics.
unsafe impl Send for SparseMemoryBlock {}
unsafe impl Sync for SparseMemoryBlock {}

impl SparseMemoryBlock {
    /// Create a new sparse memory block.
    ///
    /// `size` is the total virtual address range to reserve.
    /// `page_init` is called with a mutable slice of each freshly-committed page.
    /// `fill` optionally provides a block whose contents are mapped across the
    /// entire range (repeated as necessary).
    ///
    /// # Errors
    ///
    /// Returns an error if the virtual reservation fails.
    ///
    /// # Panics
    ///
    /// Panics if `fill` is provided but its size is not page-aligned.
    pub fn new(
        size: usize,
        page_init: PageInitFn,
        fill: Option<&MemoryBlock>,
    ) -> MemoryResult<Self> {
        let page_size = MemoryBlock::get_page_size();

        let reserved_block = MemoryBlock::new(
            size,
            MemoryAllocationFlags::RESERVE | MemoryAllocationFlags::VIEW_COMPATIBLE,
        )?;

        if let Some(fill_block) = fill {
            assert!(
                fill_block.size() % page_size == 0,
                "fill memory block should be page aligned"
            );

            let mut offset = 0;
            while offset < size {
                let chunk = fill_block.size().min(size - offset);
                // Copy fill block data into the reserved region.
                // In the C# version this uses MapView; in our Rust version we
                // commit + copy since we don't have view-mapping yet.
                reserved_block.commit(offset, chunk)?;
                let src_span = unsafe { fill_block.get_span(0, chunk) };
                reserved_block.write(offset, src_span);
                offset += fill_block.size();
            }
        }

        let pages = size.div_ceil(page_size);
        let bitmap_entries = pages.div_ceil(64);

        let mut mapped_bitmap = Vec::with_capacity(bitmap_entries);
        for _ in 0..bitmap_entries {
            mapped_bitmap.push(AtomicU64::new(0));
        }

        Ok(Self {
            page_init,
            page_size,
            reserved_block,
            mapped_blocks: Mutex::new(MappedState {
                current_block: None,
                current_usage: 0,
                prior_blocks: Vec::new(),
            }),
            mapped_bitmap,
        })
    }

    /// Reference to the reserved memory block.
    #[must_use]
    pub const fn block(&self) -> &MemoryBlock {
        &self.reserved_block
    }

    /// Ensure that the page containing `offset` is committed and initialized.
    ///
    /// This is safe to call from multiple threads concurrently. Each page
    /// will be initialized exactly once.
    pub fn ensure_mapped(&self, offset: usize) {
        let page_index = offset / self.page_size;
        let bitmap_index = page_index >> 6;
        let bit = 1_u64 << (page_index & 63);

        // Fast path: already mapped.
        if self.mapped_bitmap[bitmap_index].load(Ordering::Acquire) & bit != 0 {
            return;
        }

        // Slow path: take lock and double-check.
        let mut state = self.mapped_blocks.lock();

        let entry = self.mapped_bitmap[bitmap_index].load(Ordering::Acquire);
        if entry & bit != 0 {
            return;
        }

        self.map_page(&mut state, offset & !(self.page_size - 1));

        self.mapped_bitmap[bitmap_index].store(entry | bit, Ordering::Release);
    }

    /// Commit a single page from a sub-block and initialize it.
    fn map_page(&self, state: &mut MappedState, page_offset: usize) {
        // Check if we need a new sub-block.
        let need_new = state.current_block.is_none() || state.current_usage >= MAP_GRANULARITY;

        if need_new {
            // Retire the old block, if any.
            if let Some(old) = state.current_block.take() {
                state.prior_blocks.push(old);
            }

            let block = MemoryBlock::new(MAP_GRANULARITY, MemoryAllocationFlags::NONE)
                .expect("failed to allocate sparse sub-block");

            state.current_block = Some(block);
            state.current_usage = 0;
        }

        let block = state.current_block.as_ref().unwrap();
        let usage = state.current_usage;

        // Initialize the page via callback.
        // SAFETY: `usage..usage+page_size` is within the just-allocated sub-block.
        let init_slice =
            unsafe { std::slice::from_raw_parts_mut(block.pointer().add(usage), self.page_size) };
        (self.page_init)(init_slice);

        // Copy initialized data into the reserved block at the target offset.
        self.reserved_block
            .commit(page_offset, self.page_size)
            .expect("failed to commit page in sparse block");
        self.reserved_block.write(page_offset, init_slice);

        state.current_usage += self.page_size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_mapped_initializes_page() {
        let page_size = MemoryBlock::get_page_size();
        let total_size = page_size * 4;

        let sparse =
            SparseMemoryBlock::new(total_size, Box::new(|page| page.fill(0xAB)), None).unwrap();

        // Page 0 is not yet committed
        sparse.ensure_mapped(0);

        // Read back the initialized page
        let mut buf = vec![0u8; page_size];
        sparse.block().read(0, &mut buf);
        assert!(buf.iter().all(|&b| b == 0xAB));
    }

    #[test]
    fn double_ensure_is_idempotent() {
        let page_size = MemoryBlock::get_page_size();
        let total_size = page_size * 2;

        let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter2 = counter.clone();

        let sparse = SparseMemoryBlock::new(
            total_size,
            Box::new(move |page| {
                counter2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                page.fill(0xFF);
            }),
            None,
        )
        .unwrap();

        sparse.ensure_mapped(0);
        sparse.ensure_mapped(0);

        // init should have been called only once
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn multiple_pages() {
        let page_size = MemoryBlock::get_page_size();
        let total_size = page_size * 4;

        let sparse = SparseMemoryBlock::new(
            total_size,
            Box::new(|page| {
                // Fill with the page number based on first byte address
                page.fill(0xCD);
            }),
            None,
        )
        .unwrap();

        sparse.ensure_mapped(0);
        sparse.ensure_mapped(page_size);
        sparse.ensure_mapped(page_size * 3);

        let mut buf = vec![0u8; page_size];
        sparse.block().read(page_size, &mut buf);
        assert!(buf.iter().all(|&b| b == 0xCD));
    }
}
