// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Safe wrapper around a raw pointer and length.
//!
//! Corresponds to C# `Ryujinx.Memory.NativeMemoryManager<T>`.

/// Thin wrapper that borrows a region of native memory as a typed slice.
///
/// Unlike the C# counterpart, which extends `MemoryManager<T>`, the Rust
/// version simply stores a pointer and length and produces slices on
/// demand. Safety invariants are upheld by the caller who constructs
/// this type.
pub struct NativeMemoryManager<T> {
    pointer: *mut T,
    length: usize,
}

// SAFETY: The caller that constructs `NativeMemoryManager` guarantees
// the pointer is valid for the given length and safe to share between
// threads (the underlying memory is pinned native memory).
unsafe impl<T: Send> Send for NativeMemoryManager<T> {}
unsafe impl<T: Sync> Sync for NativeMemoryManager<T> {}

impl<T> NativeMemoryManager<T> {
    /// Create a new native memory manager from a raw pointer and length.
    ///
    /// # Safety
    ///
    /// * `pointer` must be valid for reads and writes of `length * size_of::<T>()` bytes.
    /// * The memory must remain valid for the lifetime of this struct.
    /// * The memory must not be aliased mutably elsewhere while this struct exists.
    #[must_use]
    pub const unsafe fn new(pointer: *mut T, length: usize) -> Self {
        Self { pointer, length }
    }

    /// Create from a `usize` address and element count.
    ///
    /// # Safety
    ///
    /// Same requirements as [`Self::new`].
    #[must_use]
    pub const unsafe fn from_address(address: usize, length: usize) -> Self {
        Self {
            pointer: address as *mut T,
            length,
        }
    }

    /// Raw pointer to the memory.
    #[must_use]
    pub const fn pointer(&self) -> *mut T {
        self.pointer
    }

    /// Number of elements.
    #[must_use]
    pub const fn length(&self) -> usize {
        self.length
    }

    /// Get an immutable slice over the entire region.
    ///
    /// # Safety
    ///
    /// The caller must ensure no mutable references exist to this memory.
    #[must_use]
    pub const unsafe fn as_slice(&self) -> &[T] {
        unsafe { core::slice::from_raw_parts(self.pointer, self.length) }
    }

    /// Get a mutable slice over the entire region.
    ///
    /// # Safety
    ///
    /// The caller must ensure exclusive access to this memory.
    #[must_use]
    pub const unsafe fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.pointer, self.length) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let mut data = vec![1u32, 2, 3, 4, 5];
        let mgr = unsafe { NativeMemoryManager::new(data.as_mut_ptr(), data.len()) };

        assert_eq!(mgr.length(), 5);
        let slice = unsafe { mgr.as_slice() };
        assert_eq!(slice, &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn mut_slice() {
        let mut data = vec![0u8; 4];
        let mut mgr = unsafe { NativeMemoryManager::new(data.as_mut_ptr(), data.len()) };

        let slice = unsafe { mgr.as_mut_slice() };
        slice[0] = 0xFF;
        slice[3] = 0xAB;
        assert_eq!(data, vec![0xFF, 0, 0, 0xAB]);
    }

    #[test]
    fn from_address() {
        let mut data = vec![10u64, 20, 30];
        let addr = data.as_mut_ptr() as usize;
        let mgr = unsafe { NativeMemoryManager::<u64>::from_address(addr, 3) };
        assert_eq!(mgr.pointer() as usize, addr);
        assert_eq!(mgr.length(), 3);
    }
}
