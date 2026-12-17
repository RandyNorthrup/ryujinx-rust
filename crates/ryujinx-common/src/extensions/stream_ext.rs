// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Extension trait for writing typed values to a `Write` sink.

use std::io::{self, Write};

/// Extensions for `Write` to write structured data.
pub trait StreamWriteExt: Write {
    /// Write a little-endian `i32`.
    ///
    /// # Errors
    ///
    /// Propagates I/O errors.
    fn write_i32_le(&mut self, value: i32) -> io::Result<()> {
        self.write_all(&value.to_le_bytes())
    }

    /// Write a little-endian `i64`.
    ///
    /// # Errors
    ///
    /// Propagates I/O errors.
    fn write_i64_le(&mut self, value: i64) -> io::Result<()> {
        self.write_all(&value.to_le_bytes())
    }

    /// Write a little-endian `u32`.
    ///
    /// # Errors
    ///
    /// Propagates I/O errors.
    fn write_u32_le(&mut self, value: u32) -> io::Result<()> {
        self.write_all(&value.to_le_bytes())
    }

    /// Write a little-endian `u64`.
    ///
    /// # Errors
    ///
    /// Propagates I/O errors.
    fn write_u64_le(&mut self, value: u64) -> io::Result<()> {
        self.write_all(&value.to_le_bytes())
    }

    /// Copy the entire contents of another stream into this one.
    ///
    /// # Errors
    ///
    /// Propagates I/O errors.
    fn write_stream<R: io::Read>(&mut self, source: &mut R) -> io::Result<u64> {
        io::copy(source, self)
    }
}

/// Blanket implementation for all `Write` types.
impl<W: Write + ?Sized> StreamWriteExt for W {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn write_i32_le() {
        let mut buf = Vec::new();
        buf.write_i32_le(0x1234_5678).unwrap();
        assert_eq!(buf, 0x1234_5678i32.to_le_bytes());
    }

    #[test]
    fn write_stream_copies() {
        let src_data = vec![1u8, 2, 3, 4, 5];
        let mut src = Cursor::new(src_data.clone());
        let mut dst = Vec::new();
        dst.write_stream(&mut src).unwrap();
        assert_eq!(dst, src_data);
    }

    #[test]
    fn write_i64_le() {
        let mut buf = Vec::new();
        buf.write_i64_le(-42).unwrap();
        assert_eq!(buf, (-42i64).to_le_bytes());
    }

    #[test]
    fn write_u32_le() {
        let mut buf = Vec::new();
        buf.write_u32_le(0xDEAD_BEEF).unwrap();
        assert_eq!(buf, 0xDEAD_BEEFu32.to_le_bytes());
    }

    #[test]
    fn write_u64_le() {
        let mut buf = Vec::new();
        buf.write_u64_le(0xCAFE_BABE_1234_5678).unwrap();
        assert_eq!(buf, 0xCAFE_BABE_1234_5678u64.to_le_bytes());
    }

    #[test]
    fn write_sequential_round_trip() {
        use crate::extensions::binary_reader_ext::BinaryReaderExt;
        let mut buf = Vec::new();
        buf.write_i32_le(100).unwrap();
        buf.write_u64_le(200).unwrap();
        buf.write_i64_le(-300).unwrap();
        let mut cursor = Cursor::new(&buf[..]);
        assert_eq!(cursor.read_i32_le().unwrap(), 100);
        assert_eq!(cursor.read_u64_le().unwrap(), 200);
        assert_eq!(cursor.read_i64_le().unwrap(), -300);
    }
}
