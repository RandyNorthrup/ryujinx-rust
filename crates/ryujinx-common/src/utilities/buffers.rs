// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Fixed-size inline buffer.
//!
//! Corresponds to C# `Ryujinx.Common.Utilities.Buffer16`.

/// A 16-byte inline buffer.
///
/// Avoids heap allocation for small, fixed-size data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Buffer16 {
    data: [u8; 16],
}

impl Buffer16 {
    /// Create a new zero-filled buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self { data: [0; 16] }
    }

    /// Create from raw bytes.
    #[must_use]
    pub const fn from_bytes(data: [u8; 16]) -> Self {
        Self { data }
    }

    /// Access the underlying bytes as a slice.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Access the underlying bytes as a mutable slice.
    pub const fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Get the byte at the given index.
    ///
    /// # Panics
    ///
    /// Panics if `index >= 16`.
    #[must_use]
    pub const fn get(&self, index: usize) -> u8 {
        self.data[index]
    }

    /// Set the byte at the given index.
    ///
    /// # Panics
    ///
    /// Panics if `index >= 16`.
    pub const fn set(&mut self, index: usize, value: u8) {
        self.data[index] = value;
    }
}

impl std::ops::Index<usize> for Buffer16 {
    type Output = u8;

    fn index(&self, index: usize) -> &u8 {
        &self.data[index]
    }
}

impl std::ops::IndexMut<usize> for Buffer16 {
    fn index_mut(&mut self, index: usize) -> &mut u8 {
        &mut self.data[index]
    }
}

impl AsRef<[u8]> for Buffer16 {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

impl AsMut<[u8]> for Buffer16 {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

impl From<[u8; 16]> for Buffer16 {
    fn from(data: [u8; 16]) -> Self {
        Self { data }
    }
}

impl From<Buffer16> for [u8; 16] {
    fn from(buf: Buffer16) -> Self {
        buf.data
    }
}

impl std::fmt::Display for Buffer16 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for b in &self.data {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_is_zeroed() {
        let buf = Buffer16::new();
        assert_eq!(buf.as_bytes(), &[0u8; 16]);
    }

    #[test]
    fn from_bytes_round_trip() {
        let data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let buf = Buffer16::from_bytes(data);
        assert_eq!(<[u8; 16]>::from(buf), data);
    }

    #[test]
    fn index_access() {
        let mut buf = Buffer16::new();
        buf[0] = 0xAB;
        buf[15] = 0xCD;
        assert_eq!(buf[0], 0xAB);
        assert_eq!(buf[15], 0xCD);
    }

    #[test]
    fn display_format() {
        let buf = Buffer16::from_bytes([
            0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let s = format!("{buf}");
        assert_eq!(s, "0123456789abcdef0000000000000000");
    }

    #[test]
    fn as_bytes_mut_write() {
        let mut buf = Buffer16::new();
        let bytes = buf.as_bytes_mut();
        bytes[0] = 0xDE;
        bytes[15] = 0xAD;
        assert_eq!(buf.get(0), 0xDE);
        assert_eq!(buf.get(15), 0xAD);
    }

    #[test]
    fn as_mut_trait() {
        let mut buf = Buffer16::new();
        let slice: &mut [u8] = buf.as_mut();
        slice[7] = 42;
        assert_eq!(buf[7], 42);
    }

    #[test]
    fn as_ref_trait() {
        let buf = Buffer16::from_bytes([1; 16]);
        let slice: &[u8] = buf.as_ref();
        assert_eq!(slice.len(), 16);
        assert!(slice.iter().all(|&b| b == 1));
    }

    #[test]
    fn get_set() {
        let mut buf = Buffer16::new();
        buf.set(5, 0xFF);
        assert_eq!(buf.get(5), 0xFF);
        assert_eq!(buf.get(4), 0);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn get_out_of_bounds() {
        let buf = Buffer16::new();
        let _ = buf.get(16);
    }

    #[test]
    fn default_is_zeroed() {
        let buf = Buffer16::default();
        assert_eq!(buf, Buffer16::new());
    }

    #[test]
    fn from_array_into_array() {
        let data = [0xAA; 16];
        let buf: Buffer16 = data.into();
        let back: [u8; 16] = buf.into();
        assert_eq!(back, data);
    }
}
