// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Platform-specific memory management dispatch.
//!
//! Corresponds to C# `Ryujinx.Memory.MemoryManagement` and platform backends.
//!
//! Routes operations to Unix (mmap) or Windows (`VirtualAlloc`) implementations.

#[cfg(unix)]
mod unix;
#[cfg(windows)]
mod windows;

use crate::enums::MemoryPermission;
use crate::errors::MemoryResult;

/// Allocate committed memory.
///
/// # Errors
///
/// Returns an error if the platform allocation fails.
pub fn allocate(size: usize, for_jit: bool) -> MemoryResult<*mut u8> {
    #[cfg(unix)]
    {
        unix::allocate(size, for_jit)
    }
    #[cfg(windows)]
    {
        windows::allocate(size, for_jit)
    }
}

/// Reserve address space without committing physical pages.
///
/// # Errors
///
/// Returns an error if the platform reservation fails.
pub fn reserve(size: usize, for_jit: bool) -> MemoryResult<*mut u8> {
    #[cfg(unix)]
    {
        unix::reserve(size, for_jit)
    }
    #[cfg(windows)]
    {
        windows::reserve(size, for_jit)
    }
}

/// Commit physical pages to a previously reserved region.
///
/// # Errors
///
/// Returns an error if the platform commit fails.
pub fn commit(address: *mut u8, size: usize, for_jit: bool) -> MemoryResult<()> {
    #[cfg(unix)]
    {
        unix::commit(address, size, for_jit)
    }
    #[cfg(windows)]
    {
        windows::commit(address, size, for_jit)
    }
}

/// Decommit physical pages, returning them to the OS.
///
/// # Errors
///
/// Returns an error if the platform decommit fails.
pub fn decommit(address: *mut u8, size: usize) -> MemoryResult<()> {
    #[cfg(unix)]
    {
        unix::decommit(address, size)
    }
    #[cfg(windows)]
    {
        windows::decommit(address, size)
    }
}

/// Change memory protection for a region.
///
/// # Errors
///
/// Returns an error if the protection change fails.
pub fn reprotect(address: *mut u8, size: usize, permission: MemoryPermission) -> MemoryResult<()> {
    #[cfg(unix)]
    {
        unix::reprotect(address, size, permission)
    }
    #[cfg(windows)]
    {
        windows::reprotect(address, size, permission)
    }
}

/// Free a previously allocated or reserved memory region.
///
/// # Safety
///
/// The caller must ensure that `address` was returned by [`allocate`] or
/// [`reserve`], and that `size` matches the original allocation.
pub unsafe fn free(address: *mut u8, size: usize) -> MemoryResult<()> {
    #[cfg(unix)]
    {
        // SAFETY: caller guarantees address/size match a prior allocation.
        unsafe { unix::free(address, size) }
    }
    #[cfg(windows)]
    {
        // SAFETY: caller guarantees address/size match a prior allocation.
        unsafe { windows::free(address, size) }
    }
}

/// Get the OS page size.
#[must_use]
pub fn get_page_size() -> usize {
    #[cfg(unix)]
    {
        unix::get_page_size()
    }
    #[cfg(windows)]
    {
        windows::get_page_size()
    }
}
