// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Safe byte reinterpretation helpers.
//!
//! These functions provide the Rust equivalent of C#'s `SpanHelpers`
//! using safe slice-to-byte conversions via `byteorder` style casting.

/// Reinterpret a `&T` as a byte slice.
///
/// # Safety
///
/// This is safe because `T: Copy` guarantees no interior mutability or
/// drop glue, and we only read the bytes.
#[inline]
#[must_use]
pub const fn as_byte_slice<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: T: Copy guarantees plain-old-data semantics.
    // The returned slice borrows `val` for the correct lifetime.
    unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(val).cast::<u8>(),
            std::mem::size_of::<T>(),
        )
    }
}

/// Reinterpret a mutable `&mut T` as a mutable byte slice.
///
/// # Safety
///
/// This is safe because `T: Copy` guarantees no interior mutability or
/// drop glue.
#[inline]
pub const fn as_byte_slice_mut<T: Copy>(val: &mut T) -> &mut [u8] {
    // SAFETY: T: Copy guarantees plain-old-data semantics.
    unsafe {
        std::slice::from_raw_parts_mut(
            std::ptr::from_mut(val).cast::<u8>(),
            std::mem::size_of::<T>(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u32_as_bytes() {
        let val: u32 = 0x0102_0304;
        let bytes = as_byte_slice(&val);
        assert_eq!(bytes.len(), 4);
        // Platform-specific byte order, but all 4 bytes should be present.
        let reconstructed = u32::from_ne_bytes(bytes.try_into().unwrap());
        assert_eq!(reconstructed, val);
    }

    #[test]
    fn u32_as_bytes_mut() {
        let mut val: u32 = 0;
        let bytes = as_byte_slice_mut(&mut val);
        bytes[0] = 0xFF;
        assert_ne!(val, 0);
    }

    #[test]
    fn u8_as_bytes() {
        let val: u8 = 0xAB;
        let bytes = as_byte_slice(&val);
        assert_eq!(bytes, &[0xAB]);
    }

    #[test]
    fn u16_as_bytes() {
        let val: u16 = 0x1234;
        let bytes = as_byte_slice(&val);
        assert_eq!(bytes.len(), 2);
        assert_eq!(u16::from_ne_bytes(bytes.try_into().unwrap()), val);
    }

    #[test]
    fn u64_as_bytes() {
        let val: u64 = 0x0102_0304_0506_0708;
        let bytes = as_byte_slice(&val);
        assert_eq!(bytes.len(), 8);
        assert_eq!(u64::from_ne_bytes(bytes.try_into().unwrap()), val);
    }

    #[test]
    fn i32_as_bytes() {
        let val: i32 = -1;
        let bytes = as_byte_slice(&val);
        assert_eq!(bytes.len(), 4);
        assert_eq!(i32::from_ne_bytes(bytes.try_into().unwrap()), val);
    }

    #[test]
    fn f64_as_bytes() {
        let val: f64 = std::f64::consts::PI;
        let bytes = as_byte_slice(&val);
        assert_eq!(bytes.len(), 8);
        let reconstructed = f64::from_ne_bytes(bytes.try_into().unwrap());
        assert!((reconstructed - val).abs() < f64::EPSILON);
    }

    #[test]
    fn struct_as_bytes() {
        #[derive(Clone, Copy)]
        #[repr(C)]
        struct Pair {
            a: u32,
            b: u32,
        }
        let val = Pair { a: 1, b: 2 };
        let bytes = as_byte_slice(&val);
        assert_eq!(bytes.len(), 8);
    }

    #[test]
    fn mut_round_trip() {
        let mut val: u64 = 0;
        let bytes = as_byte_slice_mut(&mut val);
        bytes.fill(0xFF);
        assert_eq!(val, u64::MAX);
    }
}
