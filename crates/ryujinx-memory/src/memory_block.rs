// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Physical memory block with platform-specific backing.
//!
//! Corresponds to C# `Ryujinx.Memory.MemoryBlock`.

use std::ptr;

use crate::enums::{MemoryAllocationFlags, MemoryPermission};
use crate::errors::{MemoryError, MemoryResult};
use crate::platform;

/// A contiguous block of physical memory backed by platform allocations.
///
/// Supports commit/decommit for on-demand page allocation, and
/// reprotection for memory tracking.
pub struct MemoryBlock {
    pointer: *mut u8,
    size: usize,
    for_jit: bool,
}

// SAFETY: The raw pointer is used exclusively through &self / &mut self methods,
// and the backing memory is owned by this struct. It is safe to send across
// threads as long as concurrent access is synchronized externally.
unsafe impl Send for MemoryBlock {}
// SAFETY: All mutation goes through &mut self or atomic operations.
unsafe impl Sync for MemoryBlock {}

impl MemoryBlock {
    /// Allocate a new memory block.
    ///
    /// # Errors
    ///
    /// Returns an error if the platform allocation fails.
    pub fn new(size: usize, flags: MemoryAllocationFlags) -> MemoryResult<Self> {
        let for_jit = flags.contains(MemoryAllocationFlags::JIT);

        let pointer = if flags.contains(MemoryAllocationFlags::RESERVE)
            || flags.contains(MemoryAllocationFlags::NO_MAP)
        {
            platform::reserve(size, for_jit)?
        } else {
            platform::allocate(size, for_jit)?
        };

        Ok(Self {
            pointer,
            size,
            for_jit,
        })
    }

    /// Raw pointer to the beginning of the block.
    #[must_use]
    pub const fn pointer(&self) -> *mut u8 {
        self.pointer
    }

    /// Size of the block in bytes.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Commit physical pages for a region within this block.
    ///
    /// # Errors
    ///
    /// Returns an error if the platform commit fails.
    pub fn commit(&self, offset: usize, size: usize) -> MemoryResult<()> {
        self.validate_range(offset, size)?;
        // SAFETY: offset is validated to be within the block.
        let addr = unsafe { self.pointer.add(offset) };
        platform::commit(addr, size, self.for_jit)
    }

    /// Decommit physical pages, returning them to the OS.
    ///
    /// # Errors
    ///
    /// Returns an error if the platform decommit fails.
    pub fn decommit(&self, offset: usize, size: usize) -> MemoryResult<()> {
        self.validate_range(offset, size)?;
        // SAFETY: offset is validated to be within the block.
        let addr = unsafe { self.pointer.add(offset) };
        platform::decommit(addr, size)
    }

    /// Change memory protection for a region within this block.
    ///
    /// # Errors
    ///
    /// Returns an error if the protection change fails.
    pub fn reprotect(
        &self,
        offset: usize,
        size: usize,
        permission: MemoryPermission,
    ) -> MemoryResult<()> {
        self.validate_range(offset, size)?;
        // SAFETY: offset is validated to be within the block.
        let addr = unsafe { self.pointer.add(offset) };
        platform::reprotect(addr, size, permission)
    }

    /// Read bytes from the block into a buffer.
    ///
    /// # Panics
    ///
    /// Panics if the range is out of bounds.
    pub fn read(&self, offset: usize, data: &mut [u8]) {
        self.validate_range(offset, data.len())
            .expect("read out of bounds");
        // SAFETY: The range has been validated.
        unsafe {
            ptr::copy_nonoverlapping(self.pointer.add(offset), data.as_mut_ptr(), data.len());
        }
    }

    /// Read a value of type T from the block.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the memory at `offset` contains a validly
    /// initialized value of type `T`, and that `offset + size_of::<T>()` does
    /// not exceed the block size.
    #[must_use]
    pub const unsafe fn read_val<T: Copy>(&self, offset: usize) -> T {
        // SAFETY: caller guarantees alignment and bounds.
        unsafe { self.pointer.add(offset).cast::<T>().read_unaligned() }
    }

    /// Write bytes to the block.
    ///
    /// # Panics
    ///
    /// Panics if the range is out of bounds.
    pub fn write(&self, offset: usize, data: &[u8]) {
        self.validate_range(offset, data.len())
            .expect("write out of bounds");
        // SAFETY: The range has been validated.
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), self.pointer.add(offset), data.len());
        }
    }

    /// Write a value of type T to the block.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `offset + size_of::<T>()` does not exceed
    /// the block size.
    pub const unsafe fn write_val<T: Copy>(&self, offset: usize, value: T) {
        // SAFETY: caller guarantees bounds.
        unsafe {
            self.pointer.add(offset).cast::<T>().write_unaligned(value);
        }
    }

    /// Copy bytes within the block.
    ///
    /// # Panics
    ///
    /// Panics if either range exceeds the block.
    pub fn copy_within(&self, dst_offset: usize, src_offset: usize, size: usize) {
        self.validate_range(dst_offset, size)
            .expect("copy dst out of bounds");
        self.validate_range(src_offset, size)
            .expect("copy src out of bounds");
        // SAFETY: Both ranges validated.
        unsafe {
            let src = self.pointer.add(src_offset);
            let dst = self.pointer.add(dst_offset);
            ptr::copy(src, dst, size);
        }
    }

    /// Fill a region with a byte value.
    ///
    /// # Panics
    ///
    /// Panics if the range is out of bounds.
    pub fn fill(&self, offset: usize, size: usize, value: u8) {
        self.validate_range(offset, size)
            .expect("fill out of bounds");
        // SAFETY: Range validated.
        unsafe {
            ptr::write_bytes(self.pointer.add(offset), value, size);
        }
    }

    /// Get a slice view of a region in the block.
    ///
    /// # Safety
    ///
    /// The caller must ensure the memory region is committed and properly
    /// initialized.
    ///
    /// # Panics
    ///
    /// Panics if `offset + size` exceeds the block size.
    #[must_use]
    pub unsafe fn get_span(&self, offset: usize, size: usize) -> &[u8] {
        self.validate_range(offset, size)
            .expect("get_span out of bounds");
        // SAFETY: Range validated, caller ensures memory is committed.
        unsafe { std::slice::from_raw_parts(self.pointer.add(offset), size) }
    }

    /// Get a mutable slice view of a region in the block.
    ///
    /// # Safety
    ///
    /// The caller must ensure the memory region is committed and that
    /// no other references to this region exist.
    ///
    /// # Panics
    ///
    /// Panics if `offset + size` exceeds the block size.
    #[must_use]
    pub unsafe fn get_span_mut(&mut self, offset: usize, size: usize) -> &mut [u8] {
        self.validate_range(offset, size)
            .expect("get_span_mut out of bounds");
        // SAFETY: Range validated, caller ensures exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.pointer.add(offset), size) }
    }

    /// Get the OS page size.
    #[must_use]
    pub fn get_page_size() -> usize {
        platform::get_page_size()
    }

    /// Validate that `[offset, offset + size)` is within the block.
    fn validate_range(&self, offset: usize, size: usize) -> MemoryResult<()> {
        if offset.checked_add(size).is_some_and(|end| end <= self.size) {
            Ok(())
        } else {
            Err(MemoryError::OutOfRange {
                address: offset as u64,
                size: size as u64,
                limit: self.size as u64,
            })
        }
    }
}

impl Drop for MemoryBlock {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            // SAFETY: pointer and size were set during construction from a
            // successful platform allocation.
            let _ = unsafe { platform::free(self.pointer, self.size) };
            self.pointer = ptr::null_mut();
        }
    }
}

impl std::fmt::Debug for MemoryBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryBlock")
            .field("pointer", &self.pointer)
            .field("size", &format_args!("0x{:X}", self.size))
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_and_write() {
        let block = MemoryBlock::new(4096, MemoryAllocationFlags::NONE).expect("allocation failed");
        block.write(0, &[1, 2, 3, 4]);
        let mut buf = [0u8; 4];
        block.read(0, &mut buf);
        assert_eq!(buf, [1, 2, 3, 4]);
    }

    #[test]
    fn fill_block() {
        let block = MemoryBlock::new(4096, MemoryAllocationFlags::NONE).expect("allocation failed");
        block.fill(0, 256, 0xAA);
        let mut buf = [0u8; 4];
        block.read(0, &mut buf);
        assert_eq!(buf, [0xAA; 4]);
    }

    #[test]
    fn copy_within_block() {
        let block = MemoryBlock::new(4096, MemoryAllocationFlags::NONE).expect("allocation failed");
        block.write(0, &[10, 20, 30, 40]);
        block.copy_within(256, 0, 4);
        let mut buf = [0u8; 4];
        block.read(256, &mut buf);
        assert_eq!(buf, [10, 20, 30, 40]);
    }

    #[test]
    fn out_of_range_returns_error() {
        let block = MemoryBlock::new(4096, MemoryAllocationFlags::NONE).expect("allocation failed");
        assert!(block.validate_range(4000, 200).is_err());
    }

    #[test]
    fn read_write_val() {
        let block = MemoryBlock::new(4096, MemoryAllocationFlags::NONE).expect("allocation failed");
        // SAFETY: block is committed and 4096 bytes, writing u32 at offset 0 is valid.
        unsafe {
            block.write_val::<u32>(0, 0xDEAD_BEEF);
            let val = block.read_val::<u32>(0);
            assert_eq!(val, 0xDEAD_BEEF);
        };
    }

    #[test]
    fn reserve_and_commit() {
        let block =
            MemoryBlock::new(4096 * 4, MemoryAllocationFlags::RESERVE).expect("reserve failed");
        block.commit(0, 4096).expect("commit failed");
        block.write(0, &[42]);
        let mut buf = [0u8; 1];
        block.read(0, &mut buf);
        assert_eq!(buf[0], 42);
    }

    #[test]
    fn get_page_size_nonzero() {
        assert!(MemoryBlock::get_page_size() > 0);
    }

    #[test]
    fn decommit_and_recommit() {
        let block =
            MemoryBlock::new(4096 * 4, MemoryAllocationFlags::RESERVE).expect("reserve failed");
        block.commit(0, 4096).expect("commit failed");
        block.write(0, &[99]);
        block.decommit(0, 4096).expect("decommit failed");
        block.commit(0, 4096).expect("recommit failed");
        let mut buf = [0u8; 1];
        block.read(0, &mut buf);
        // After decommit + recommit, the page contents are zeroed.
        assert_eq!(buf[0], 0);
    }

    #[test]
    fn reprotect_read_only() {
        let block = MemoryBlock::new(4096, MemoryAllocationFlags::NONE).expect("alloc failed");
        block.write(0, &[1, 2, 3]);
        block
            .reprotect(0, 4096, MemoryPermission::READ)
            .expect("reprotect failed");
        // Reading should still work after reprotect to READ.
        let mut buf = [0u8; 3];
        block.read(0, &mut buf);
        assert_eq!(buf, [1, 2, 3]);
        // Restore RW so Drop can clean up properly.
        block
            .reprotect(0, 4096, MemoryPermission::READ_WRITE)
            .expect("restore failed");
    }

    #[test]
    fn get_span_round_trip() {
        let mut block = MemoryBlock::new(4096, MemoryAllocationFlags::NONE).expect("alloc failed");
        block.write(0, &[10, 20, 30, 40, 50]);
        // SAFETY: block is committed and initialized.
        let span = unsafe { block.get_span(0, 5) };
        assert_eq!(span, &[10, 20, 30, 40, 50]);
        // SAFETY: we have &mut block, exclusive access.
        let span_mut = unsafe { block.get_span_mut(0, 5) };
        span_mut[2] = 99;
        let mut buf = [0u8; 5];
        block.read(0, &mut buf);
        assert_eq!(buf, [10, 20, 99, 40, 50]);
    }

    #[test]
    fn debug_format() {
        let block = MemoryBlock::new(4096, MemoryAllocationFlags::NONE).expect("alloc failed");
        let dbg = format!("{block:?}");
        assert!(dbg.contains("MemoryBlock"));
        assert!(dbg.contains("0x1000"));
    }

    #[test]
    fn validate_range_boundary() {
        let block = MemoryBlock::new(4096, MemoryAllocationFlags::NONE).expect("alloc failed");
        // Exactly at the boundary should succeed.
        assert!(block.validate_range(0, 4096).is_ok());
        // One byte past should fail.
        assert!(block.validate_range(0, 4097).is_err());
        // Overflow should fail.
        assert!(block.validate_range(usize::MAX, 1).is_err());
    }

    #[test]
    fn size_and_pointer() {
        let block = MemoryBlock::new(8192, MemoryAllocationFlags::NONE).expect("alloc failed");
        assert_eq!(block.size(), 8192);
        assert!(!block.pointer().is_null());
    }

    #[test]
    fn commit_out_of_range() {
        let block = MemoryBlock::new(4096, MemoryAllocationFlags::RESERVE).expect("reserve failed");
        assert!(block.commit(4096, 4096).is_err());
    }
}
