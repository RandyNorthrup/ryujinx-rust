// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sequential reader over a byte slice.
//!
//! Corresponds to C# `Ryujinx.Common.Memory.SpanReader` (ref struct).

use std::io;

/// A cursor-based reader over a byte slice.
///
/// Reads primitives and sub-slices sequentially, advancing an internal offset.
pub struct SpanReader<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> SpanReader<'a> {
    /// Create a reader over `data` starting at offset 0.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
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

    /// Read a value of type `T` (little-endian for multi-byte types).
    ///
    /// # Errors
    ///
    /// Returns `UnexpectedEof` if not enough bytes remain.
    pub fn read<T: ReadFromBytes>(&mut self) -> io::Result<T> {
        let size = std::mem::size_of::<T>();
        if self.remaining() < size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "not enough data to read",
            ));
        }
        let val = T::read_from_bytes(&self.data[self.offset..self.offset + size]);
        self.offset += size;
        Ok(val)
    }

    /// Try to read a value; returns `None` on EOF instead of an error.
    pub fn try_read<T: ReadFromBytes>(&mut self) -> Option<T> {
        self.read().ok()
    }

    /// Get a sub-slice of `size` bytes at the current position and advance.
    ///
    /// # Errors
    ///
    /// Returns `UnexpectedEof` if not enough bytes remain.
    pub fn get_span(&mut self, size: usize) -> io::Result<&'a [u8]> {
        if self.remaining() < size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "not enough data for span",
            ));
        }
        let slice = &self.data[self.offset..self.offset + size];
        self.offset += size;
        Ok(slice)
    }

    /// Get a sub-slice, clamped to available data.
    #[must_use]
    pub fn get_span_safe(&mut self, size: usize) -> &'a [u8] {
        let actual = size.min(self.remaining());
        let slice = &self.data[self.offset..self.offset + actual];
        self.offset += actual;
        slice
    }

    /// Read a value at a specific offset without advancing.
    ///
    /// # Errors
    ///
    /// Returns an error if reading at `offset` would exceed bounds.
    pub fn read_at<T: ReadFromBytes>(&self, offset: usize) -> io::Result<T> {
        let size = std::mem::size_of::<T>();
        if offset + size > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "offset out of range",
            ));
        }
        Ok(T::read_from_bytes(&self.data[offset..offset + size]))
    }

    /// Skip `size` bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if not enough bytes remain.
    pub fn skip(&mut self, size: usize) -> io::Result<()> {
        if self.remaining() < size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "cannot skip past end",
            ));
        }
        self.offset += size;
        Ok(())
    }
}

/// Trait for types that can be read from a byte slice.
pub trait ReadFromBytes: Sized {
    /// Read from exactly `size_of::<Self>()` bytes (little-endian).
    fn read_from_bytes(bytes: &[u8]) -> Self;
}

macro_rules! impl_read_from_bytes {
    ($($ty:ty),*) => {
        $(
            impl ReadFromBytes for $ty {
                fn read_from_bytes(bytes: &[u8]) -> Self {
                    let mut arr = [0u8; std::mem::size_of::<$ty>()];
                    arr.copy_from_slice(&bytes[..std::mem::size_of::<$ty>()]);
                    <$ty>::from_le_bytes(arr)
                }
            }
        )*
    };
}

impl_read_from_bytes!(u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_u32() {
        let data = 42u32.to_le_bytes();
        let mut reader = SpanReader::new(&data);
        assert_eq!(reader.read::<u32>().unwrap(), 42);
        assert_eq!(reader.remaining(), 0);
    }

    #[test]
    fn read_multiple() {
        let mut data = Vec::new();
        data.extend_from_slice(&1u16.to_le_bytes());
        data.extend_from_slice(&2u32.to_le_bytes());
        let mut reader = SpanReader::new(&data);
        assert_eq!(reader.read::<u16>().unwrap(), 1);
        assert_eq!(reader.read::<u32>().unwrap(), 2);
        assert_eq!(reader.remaining(), 0);
    }

    #[test]
    fn read_eof() {
        let data = [0u8; 2];
        let mut reader = SpanReader::new(&data);
        assert!(reader.read::<u32>().is_err());
    }

    #[test]
    fn try_read_returns_none() {
        let data = [0u8; 1];
        let mut reader = SpanReader::new(&data);
        assert!(reader.try_read::<u32>().is_none());
    }

    #[test]
    fn get_span_and_skip() {
        let data = [1, 2, 3, 4, 5, 6];
        let mut reader = SpanReader::new(&data);
        reader.skip(2).unwrap();
        let span = reader.get_span(3).unwrap();
        assert_eq!(span, &[3, 4, 5]);
        assert_eq!(reader.remaining(), 1);
    }

    #[test]
    fn get_span_safe_clamps() {
        let data = [1, 2, 3];
        let mut reader = SpanReader::new(&data);
        let span = reader.get_span_safe(100);
        assert_eq!(span, &[1, 2, 3]);
    }

    #[test]
    fn read_at_no_advance() {
        let data = 99u32.to_le_bytes();
        let reader = SpanReader::new(&data);
        assert_eq!(reader.read_at::<u32>(0).unwrap(), 99);
        assert_eq!(reader.position(), 0); // no advance
    }

    #[test]
    fn read_f32() {
        let data = std::f32::consts::PI.to_le_bytes();
        let mut reader = SpanReader::new(&data);
        let val = reader.read::<f32>().unwrap();
        assert!((val - std::f32::consts::PI).abs() < f32::EPSILON);
    }

    #[test]
    fn read_f64() {
        let data = std::f64::consts::E.to_le_bytes();
        let mut reader = SpanReader::new(&data);
        let val = reader.read::<f64>().unwrap();
        assert!((val - std::f64::consts::E).abs() < f64::EPSILON);
    }

    #[test]
    fn skip_past_eof_fails() {
        let data = [0u8; 4];
        let mut reader = SpanReader::new(&data);
        assert!(reader.skip(5).is_err());
        assert_eq!(reader.position(), 0); // position unchanged
    }

    #[test]
    fn read_at_out_of_bounds() {
        let data = [0u8; 4];
        let reader = SpanReader::new(&data);
        assert!(reader.read_at::<u64>(0).is_err());
    }

    #[test]
    fn read_u8_and_i8() {
        let data = [0xFF, 0x80];
        let mut reader = SpanReader::new(&data);
        assert_eq!(reader.read::<u8>().unwrap(), 0xFF);
        assert_eq!(reader.read::<i8>().unwrap(), -128);
    }

    #[test]
    fn empty_reader() {
        let data: &[u8] = &[];
        let reader = SpanReader::new(data);
        assert_eq!(reader.remaining(), 0);
        assert_eq!(reader.position(), 0);
    }
}
