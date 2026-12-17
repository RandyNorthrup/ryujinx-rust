// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Extension trait for reading typed values from a `Read` source.

use std::io::{self, Read};

/// Extensions for `Read` to read structured data.
pub trait BinaryReaderExt: Read {
    /// Read a little-endian `u16`.
    ///
    /// # Errors
    ///
    /// Returns an error if not enough bytes are available.
    fn read_u16_le(&mut self) -> io::Result<u16> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    /// Read a little-endian `u32`.
    ///
    /// # Errors
    ///
    /// Returns an error if not enough bytes are available.
    fn read_u32_le(&mut self) -> io::Result<u32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    /// Read a little-endian `u64`.
    ///
    /// # Errors
    ///
    /// Returns an error if not enough bytes are available.
    fn read_u64_le(&mut self) -> io::Result<u64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    /// Read a little-endian `i32`.
    ///
    /// # Errors
    ///
    /// Returns an error if not enough bytes are available.
    fn read_i32_le(&mut self) -> io::Result<i32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    /// Read a little-endian `i64`.
    ///
    /// # Errors
    ///
    /// Returns an error if not enough bytes are available.
    fn read_i64_le(&mut self) -> io::Result<i64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(i64::from_le_bytes(buf))
    }
}

/// Blanket implementation for all `Read` types.
impl<R: Read + ?Sized> BinaryReaderExt for R {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn read_u32_le() {
        let data = 0x1234_5678_u32.to_le_bytes();
        let mut cursor = Cursor::new(&data[..]);
        assert_eq!(cursor.read_u32_le().unwrap(), 0x1234_5678);
    }

    #[test]
    fn read_i64_le() {
        let data = (-42i64).to_le_bytes();
        let mut cursor = Cursor::new(&data[..]);
        assert_eq!(cursor.read_i64_le().unwrap(), -42);
    }

    #[test]
    fn read_u16_le() {
        let data = 0xABCDu16.to_le_bytes();
        let mut cursor = Cursor::new(&data[..]);
        assert_eq!(cursor.read_u16_le().unwrap(), 0xABCD);
    }

    #[test]
    fn read_u64_le() {
        let data = 0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes();
        let mut cursor = Cursor::new(&data[..]);
        assert_eq!(cursor.read_u64_le().unwrap(), 0xDEAD_BEEF_CAFE_BABE);
    }

    #[test]
    fn read_i32_le() {
        let data = (-1_000_000i32).to_le_bytes();
        let mut cursor = Cursor::new(&data[..]);
        assert_eq!(cursor.read_i32_le().unwrap(), -1_000_000);
    }

    #[test]
    fn read_from_empty_fails() {
        let data: &[u8] = &[];
        let mut cursor = Cursor::new(data);
        assert!(cursor.read_u32_le().is_err());
    }

    #[test]
    fn read_sequential() {
        let mut data = Vec::new();
        data.extend_from_slice(&1u16.to_le_bytes());
        data.extend_from_slice(&2u32.to_le_bytes());
        data.extend_from_slice(&3u64.to_le_bytes());
        let mut cursor = Cursor::new(&data[..]);
        assert_eq!(cursor.read_u16_le().unwrap(), 1);
        assert_eq!(cursor.read_u32_le().unwrap(), 2);
        assert_eq!(cursor.read_u64_le().unwrap(), 3);
    }
}
