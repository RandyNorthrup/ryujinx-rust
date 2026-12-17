// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Utility functions for reading and writing guest memory.
//!
//! Mirrors the C# `MemoryHelper` static class.

use ryujinx_memory::VirtualMemoryManager;

/// Fill a guest memory region with zeros.
pub fn fill_with_zeros<M: VirtualMemoryManager + ?Sized>(memory: &M, position: u64, size: usize) {
    let zeros = vec![0u8; size];
    memory.write(position, &zeros);
}

/// Read a `Copy` value from guest memory.
///
/// # Safety
/// The caller must ensure that the memory at `position` contains a valid
/// value of type `T`.
pub unsafe fn read_val<T: Copy, M: VirtualMemoryManager + ?Sized>(memory: &M, position: u64) -> T {
    unsafe { memory.read_val::<T>(position) }
}

/// Write a `Copy` value to guest memory and return its size.
///
/// # Safety
/// The caller must ensure that the memory at `position` is mapped and
/// large enough for a `T`.
pub unsafe fn write_val<T: Copy, M: VirtualMemoryManager + ?Sized>(
    memory: &M,
    position: u64,
    value: T,
) -> u64 {
    unsafe {
        memory.write_val(position, value);
    }
    size_of::<T>() as u64
}

/// Read a null-terminated ASCII string from guest memory.
///
/// Reads up to `max_size` bytes (or until a NUL byte) starting at
/// `position`. Returns the decoded string (excluding the NUL terminator).
pub fn read_ascii_string<M: VirtualMemoryManager + ?Sized>(
    memory: &M,
    position: u64,
    max_size: Option<usize>,
) -> String {
    let limit = max_size.unwrap_or(usize::MAX);
    let mut buf = Vec::new();
    for offset in 0..limit {
        let byte = unsafe { memory.read_val::<u8>(position + offset as u64) };
        if byte == 0 {
            break;
        }
        buf.push(byte);
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[cfg(test)]
mod tests {
    // MemoryHelper tests require a VirtualMemoryManager implementation,
    // which is provided by the concrete memory manager types. Integration
    // tests will live with those implementations.
}
