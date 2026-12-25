// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Pooled memory ownership for temporary byte buffers.
//!
//! Corresponds to C# `Ryujinx.Common.Memory.MemoryOwner`.

use std::ops::{Deref, DerefMut};

/// An owned, reference-counted byte buffer that can be cheaply cloned.
///
/// Unlike the C# version which uses a custom `ArrayPooling` layer, the Rust
/// version uses a simple `Vec<u8>` internally.  Future optimizations can swap
/// in a slab/pool allocator if profiling warrants it.
#[derive(Debug)]
pub struct MemoryOwner {
    data: Vec<u8>,
}

impl MemoryOwner {
    /// Rent a buffer with `length` bytes (contents undefined).
    #[must_use]
    pub fn rent(length: usize) -> Self {
        Self {
            data: vec![0; length],
        }
    }

    /// Rent a buffer with `length` zero-initialized bytes.
    #[must_use]
    pub fn rent_cleared(length: usize) -> Self {
        // In Rust vec![0; n] already zero-initializes.
        Self::rent(length)
    }

    /// Rent a buffer containing a copy of `src`.
    #[must_use]
    pub fn rent_copy(src: &[u8]) -> Self {
        Self { data: src.to_vec() }
    }

    /// Number of bytes in this buffer.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)] // `Vec::len` is not `const` on Rust 1.85 MSRV.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the buffer is empty.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)] // `Vec::is_empty` is not `const` on Rust 1.85 MSRV.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Consume self and return the inner `Vec<u8>`.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }
}

impl Deref for MemoryOwner {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.data
    }
}

impl DerefMut for MemoryOwner {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

impl AsRef<[u8]> for MemoryOwner {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

impl AsMut<[u8]> for MemoryOwner {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rent_zeroed() {
        let buf = MemoryOwner::rent(16);
        assert_eq!(buf.len(), 16);
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn rent_copy() {
        let src = &[1, 2, 3, 4, 5];
        let buf = MemoryOwner::rent_copy(src);
        assert_eq!(&*buf, src);
    }

    #[test]
    fn deref_mut_write() {
        let mut buf = MemoryOwner::rent(4);
        buf[0] = 0xFF;
        buf[3] = 0xAA;
        assert_eq!(buf[0], 0xFF);
        assert_eq!(buf[3], 0xAA);
    }

    #[test]
    fn into_vec() {
        let buf = MemoryOwner::rent_copy(&[10, 20, 30]);
        let v = buf.into_vec();
        assert_eq!(v, vec![10, 20, 30]);
    }

    #[test]
    fn is_empty_and_len() {
        let empty = MemoryOwner::rent(0);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);

        let non_empty = MemoryOwner::rent(10);
        assert!(!non_empty.is_empty());
        assert_eq!(non_empty.len(), 10);
    }

    #[test]
    fn rent_cleared_is_zeroed() {
        let buf = MemoryOwner::rent_cleared(64);
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn as_ref_trait() {
        let buf = MemoryOwner::rent_copy(&[1, 2, 3]);
        let slice: &[u8] = buf.as_ref();
        assert_eq!(slice, &[1, 2, 3]);
    }

    #[test]
    fn as_mut_trait() {
        let mut buf = MemoryOwner::rent(4);
        let slice: &mut [u8] = buf.as_mut();
        slice[0] = 42;
        assert_eq!(buf[0], 42);
    }
}
