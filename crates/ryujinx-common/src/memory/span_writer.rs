// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sequential writer over a mutable byte slice.
//!
//! Corresponds to C# `Ryujinx.Common.Memory.SpanWriter` (ref struct).

use std::io;

/// A cursor-based writer over a mutable byte slice.
///
/// Writes primitives and sub-slices sequentially, advancing an internal offset.
pub struct SpanWriter<'a> {
    data: &'a mut [u8],
    offset: usize,
}

impl<'a> SpanWriter<'a> {
    /// Create a writer over `data` starting at offset 0.
    pub const fn new(data: &'a mut [u8]) -> Self {
        Self { data, offset: 0 }
    }

    /// Number of bytes remaining.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.data.len() - self.offset
    }

    /// Current position.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.offset
    }

    /// Write a value of type `T` (little-endian for multi-byte types).
    ///
    /// # Errors
    ///
    /// Returns an error if not enough space remains.
    pub fn write<T: WriteToBytes>(&mut self, value: T) -> io::Result<()> {
        let size = std::mem::size_of::<T>();
        if self.remaining() < size {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "not enough space to write",
            ));
        }
        value.write_to_bytes(&mut self.data[self.offset..self.offset + size]);
        self.offset += size;
        Ok(())
    }

    /// Write raw bytes at the current position and advance.
    ///
    /// # Errors
    ///
    /// Returns an error if not enough space remains.
    pub fn write_bytes(&mut self, src: &[u8]) -> io::Result<()> {
        if self.remaining() < src.len() {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "not enough space to write bytes",
            ));
        }
        self.data[self.offset..self.offset + src.len()].copy_from_slice(src);
        self.offset += src.len();
        Ok(())
    }

    /// Write a value at a specific offset without advancing.
    ///
    /// # Errors
    ///
    /// Returns an error if the write would exceed bounds.
    pub fn write_at<T: WriteToBytes>(&mut self, offset: usize, value: T) -> io::Result<()> {
        let size = std::mem::size_of::<T>();
        if offset + size > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "offset write out of bounds",
            ));
        }
        value.write_to_bytes(&mut self.data[offset..offset + size]);
        Ok(())
    }

    /// Write raw bytes at a specific offset without advancing.
    ///
    /// # Errors
    ///
    /// Returns an error if the write would exceed bounds.
    pub fn write_bytes_at(&mut self, offset: usize, src: &[u8]) -> io::Result<()> {
        if offset + src.len() > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "offset write out of bounds",
            ));
        }
        self.data[offset..offset + src.len()].copy_from_slice(src);
        Ok(())
    }

    /// Skip `size` bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if not enough space remains.
    pub fn skip(&mut self, size: usize) -> io::Result<()> {
        if self.remaining() < size {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "cannot skip past end",
            ));
        }
        self.offset += size;
        Ok(())
    }
}

/// Trait for types that can be written into a byte slice.
pub trait WriteToBytes: Sized {
    /// Write into exactly `size_of::<Self>()` bytes (little-endian).
    fn write_to_bytes(self, dest: &mut [u8]);
}

macro_rules! impl_write_to_bytes {
    ($($ty:ty),*) => {
        $(
            impl WriteToBytes for $ty {
                fn write_to_bytes(self, dest: &mut [u8]) {
                    let bytes = self.to_le_bytes();
                    dest[..bytes.len()].copy_from_slice(&bytes);
                }
            }
        )*
    };
}

impl_write_to_bytes!(u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_u32() {
        let mut buf = [0u8; 4];
        let mut writer = SpanWriter::new(&mut buf);
        writer.write(42u32).unwrap();
        assert_eq!(u32::from_le_bytes(buf), 42);
    }

    #[test]
    fn write_multiple() {
        let mut buf = [0u8; 6];
        let mut writer = SpanWriter::new(&mut buf);
        writer.write(1u16).unwrap();
        writer.write(2u32).unwrap();
        assert_eq!(writer.remaining(), 0);
        assert_eq!(u16::from_le_bytes([buf[0], buf[1]]), 1);
        assert_eq!(u32::from_le_bytes([buf[2], buf[3], buf[4], buf[5]]), 2);
    }

    #[test]
    fn write_overflow() {
        let mut buf = [0u8; 2];
        let mut writer = SpanWriter::new(&mut buf);
        assert!(writer.write(42u32).is_err());
    }

    #[test]
    fn write_bytes_ok() {
        let mut buf = [0u8; 4];
        let mut writer = SpanWriter::new(&mut buf);
        writer.write_bytes(&[1, 2, 3, 4]).unwrap();
        assert_eq!(buf, [1, 2, 3, 4]);
    }

    #[test]
    fn write_at_no_advance() {
        let mut buf = [0u8; 8];
        let mut writer = SpanWriter::new(&mut buf);
        writer.write_at(4, 99u32).unwrap();
        assert_eq!(writer.position(), 0); // no advance
        assert_eq!(u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]), 99);
    }

    #[test]
    fn skip_advance() {
        let mut buf = [0u8; 8];
        let mut writer = SpanWriter::new(&mut buf);
        writer.skip(4).unwrap();
        assert_eq!(writer.position(), 4);
        writer.write(0xAABBu16).unwrap();
        assert_eq!(writer.position(), 6);
    }

    #[test]
    fn write_f32() {
        let mut buf = [0u8; 4];
        let mut writer = SpanWriter::new(&mut buf);
        writer.write(std::f32::consts::PI).unwrap();
        assert!((f32::from_le_bytes(buf) - std::f32::consts::PI).abs() < f32::EPSILON);
    }

    #[test]
    fn write_f64() {
        let mut buf = [0u8; 8];
        let mut writer = SpanWriter::new(&mut buf);
        writer.write(std::f64::consts::E).unwrap();
        assert!((f64::from_le_bytes(buf) - std::f64::consts::E).abs() < f64::EPSILON);
    }

    #[test]
    fn write_bytes_at_no_advance() {
        let mut buf = [0u8; 8];
        let mut writer = SpanWriter::new(&mut buf);
        writer.write_bytes_at(4, &[0xAA, 0xBB]).unwrap();
        assert_eq!(writer.position(), 0);
        assert_eq!(buf[4], 0xAA);
        assert_eq!(buf[5], 0xBB);
    }

    #[test]
    fn write_bytes_at_out_of_bounds() {
        let mut buf = [0u8; 4];
        let mut writer = SpanWriter::new(&mut buf);
        assert!(writer.write_bytes_at(3, &[1, 2]).is_err());
    }

    #[test]
    fn skip_past_end_fails() {
        let mut buf = [0u8; 4];
        let mut writer = SpanWriter::new(&mut buf);
        assert!(writer.skip(5).is_err());
        assert_eq!(writer.position(), 0);
    }

    #[test]
    fn write_bytes_overflow() {
        let mut buf = [0u8; 2];
        let mut writer = SpanWriter::new(&mut buf);
        assert!(writer.write_bytes(&[1, 2, 3]).is_err());
    }
}
