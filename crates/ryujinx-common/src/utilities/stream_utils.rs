// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Stream-to-bytes conversion utilities.
//!
//! Corresponds to C# `Ryujinx.Common.Utilities.StreamUtils`.

use std::io::Read;

/// Read an entire stream into a `Vec<u8>`.
///
/// # Errors
///
/// Returns an error if reading fails.
pub fn stream_to_bytes<R: Read>(input: &mut R) -> std::io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    input.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Read exactly `len` bytes from a stream.
///
/// # Errors
///
/// Returns an error if fewer than `len` bytes are available or reading fails.
pub fn read_exact_bytes<R: Read>(input: &mut R, len: usize) -> std::io::Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    input.read_exact(&mut buf)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn stream_to_bytes_full() {
        let data: &[u8] = &[1, 2, 3, 4, 5];
        let mut cursor = Cursor::new(data);
        let result = stream_to_bytes(&mut cursor).unwrap();
        assert_eq!(result, data);
    }

    #[test]
    fn stream_to_bytes_empty() {
        let mut cursor = Cursor::new(Vec::<u8>::new());
        let result = stream_to_bytes(&mut cursor).unwrap();
        assert_eq!(result, [] as [u8; 0]);
    }

    #[test]
    fn read_exact_ok() {
        let data: &[u8] = &[10, 20, 30, 40, 50];
        let mut cursor = Cursor::new(data);
        let result = read_exact_bytes(&mut cursor, 3).unwrap();
        assert_eq!(result, &[10, 20, 30]);
    }

    #[test]
    fn read_exact_insufficient() {
        let data: &[u8] = &[1, 2];
        let mut cursor = Cursor::new(data);
        let result = read_exact_bytes(&mut cursor, 5);
        assert!(result.is_err());
    }
}
