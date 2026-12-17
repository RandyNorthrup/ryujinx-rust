// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Windows memory management via VirtualAlloc/VirtualProtect/VirtualFree.
//!
//! Corresponds to C# `Ryujinx.Memory.MemoryManagementWindows`.

use crate::enums::MemoryPermission;
use crate::errors::{MemoryError, MemoryResult};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
};

/// Convert `MemoryPermission` to Windows memory protection constants.
const fn to_win_protection(perm: MemoryPermission) -> u32 {
    if perm.contains(MemoryPermission::EXECUTE) {
        if perm.contains(MemoryPermission::WRITE) {
            PAGE_EXECUTE_READWRITE
        } else {
            PAGE_EXECUTE_READ
        }
    } else if perm.contains(MemoryPermission::WRITE) {
        PAGE_READWRITE
    } else if perm.contains(MemoryPermission::READ) {
        PAGE_READONLY
    } else {
        PAGE_NOACCESS
    }
}

/// Allocate committed memory with RW (or RWX when `for_jit`) permissions.
pub fn allocate(size: usize, for_jit: bool) -> MemoryResult<*mut u8> {
    let prot = if for_jit {
        PAGE_EXECUTE_READWRITE
    } else {
        PAGE_READWRITE
    };
    // SAFETY: VirtualAlloc with null address allocates new pages.
    let ptr = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, prot) };

    if ptr.is_null() {
        return Err(MemoryError::Platform(format!(
            "VirtualAlloc allocate failed (size=0x{size:X}): {}",
            std::io::Error::last_os_error()
        )));
    }

    Ok(ptr.cast::<u8>())
}

/// Reserve address space without committing.
pub fn reserve(size: usize, _for_jit: bool) -> MemoryResult<*mut u8> {
    // SAFETY: MEM_RESERVE only reserves address space.
    let ptr = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS) };

    if ptr.is_null() {
        return Err(MemoryError::Platform(format!(
            "VirtualAlloc reserve failed (size=0x{size:X}): {}",
            std::io::Error::last_os_error()
        )));
    }

    Ok(ptr.cast::<u8>())
}

/// Commit physical pages to a reserved region.
pub fn commit(address: *mut u8, size: usize, for_jit: bool) -> MemoryResult<()> {
    let prot = if for_jit {
        PAGE_EXECUTE_READWRITE
    } else {
        PAGE_READWRITE
    };
    // SAFETY: address must be within a previously reserved region.
    let ptr = unsafe { VirtualAlloc(address.cast(), size, MEM_COMMIT, prot) };

    if ptr.is_null() {
        return Err(MemoryError::Platform(format!(
            "VirtualAlloc commit failed at {address:?}: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

/// Decommit physical pages.
pub fn decommit(address: *mut u8, size: usize) -> MemoryResult<()> {
    // SAFETY: address must be within a committed region.
    let ret = unsafe { VirtualFree(address.cast(), size, MEM_DECOMMIT) };

    if ret == 0 {
        return Err(MemoryError::Platform(format!(
            "VirtualFree decommit failed at {address:?}: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

/// Change memory protection.
pub fn reprotect(address: *mut u8, size: usize, permission: MemoryPermission) -> MemoryResult<()> {
    let protection = to_win_protection(permission);
    let mut old_protection: u32 = 0;

    // SAFETY: address must be within an allocated region.
    let ret = unsafe { VirtualProtect(address.cast(), size, protection, &raw mut old_protection) };

    if ret == 0 {
        return Err(MemoryError::ProtectionFailed {
            address: address as u64,
            reason: std::io::Error::last_os_error().to_string(),
        });
    }
    Ok(())
}

/// Free a memory region.
///
/// # Safety
///
/// Caller must ensure `address` was returned by [`allocate`] or [`reserve`].
pub unsafe fn free(address: *mut u8, _size: usize) -> MemoryResult<()> {
    // SAFETY: MEM_RELEASE requires size=0 and the base address.
    let ret = unsafe { VirtualFree(address.cast(), 0, MEM_RELEASE) };

    if ret == 0 {
        return Err(MemoryError::Platform(format!(
            "VirtualFree failed at {address:?}: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

/// Get the OS page size.
#[must_use]
pub fn get_page_size() -> usize {
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
    // SAFETY: GetSystemInfo always succeeds with a valid pointer.
    unsafe { GetSystemInfo(&raw mut info) };
    info.dwPageSize as usize
}
