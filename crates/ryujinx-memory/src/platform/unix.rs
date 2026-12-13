//! Unix memory management via mmap/mprotect/munmap.
//!
//! Corresponds to C# `Ryujinx.Memory.MemoryManagementUnix`.

use crate::enums::MemoryPermission;
use crate::errors::{MemoryError, MemoryResult};

/// Convert `MemoryPermission` to mmap protection flags.
const fn to_mmap_prot(perm: MemoryPermission) -> libc::c_int {
    let mut prot = libc::PROT_NONE;
    if perm.contains(MemoryPermission::READ) {
        prot |= libc::PROT_READ;
    }
    if perm.contains(MemoryPermission::WRITE) {
        prot |= libc::PROT_WRITE;
    }
    if perm.contains(MemoryPermission::EXECUTE) {
        prot |= libc::PROT_EXEC;
    }
    prot
}

/// Common mmap flags for anonymous private mappings.
const fn base_flags(for_jit: bool) -> libc::c_int {
    let base = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;

    // macOS: use MAP_JIT for JIT code regions
    #[cfg(target_os = "macos")]
    if for_jit {
        return base | libc::MAP_JIT;
    }

    #[cfg(not(target_os = "macos"))]
    let _ = for_jit;

    base
}

/// Allocate committed memory with RW permissions.
pub fn allocate(size: usize, for_jit: bool) -> MemoryResult<*mut u8> {
    let prot = if for_jit {
        libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
    } else {
        libc::PROT_READ | libc::PROT_WRITE
    };

    // SAFETY: mmap with null addr and valid size is safe. MAP_ANONYMOUS means
    // no file descriptor is required. The kernel returns page-aligned memory.
    let ptr = unsafe { libc::mmap(std::ptr::null_mut(), size, prot, base_flags(for_jit), -1, 0) };

    if ptr == libc::MAP_FAILED {
        return Err(MemoryError::Platform(format!(
            "mmap allocate failed (size=0x{size:X}): {}",
            std::io::Error::last_os_error()
        )));
    }

    Ok(ptr.cast::<u8>())
}

/// Reserve address space without committing (`PROT_NONE`).
pub fn reserve(size: usize, for_jit: bool) -> MemoryResult<*mut u8> {
    // SAFETY: same as allocate, but with PROT_NONE.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size,
            libc::PROT_NONE,
            base_flags(for_jit) | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };

    if ptr == libc::MAP_FAILED {
        return Err(MemoryError::Platform(format!(
            "mmap reserve failed (size=0x{size:X}): {}",
            std::io::Error::last_os_error()
        )));
    }

    Ok(ptr.cast::<u8>())
}

/// Commit pages by changing protection to RW.
pub fn commit(address: *mut u8, size: usize, for_jit: bool) -> MemoryResult<()> {
    let prot = if for_jit {
        libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
    } else {
        libc::PROT_READ | libc::PROT_WRITE
    };

    // SAFETY: address must be within a previously mmap'd region.
    let ret = unsafe { libc::mprotect(address.cast(), size, prot) };
    if ret != 0 {
        return Err(MemoryError::Platform(format!(
            "mprotect commit failed at {:?}: {}",
            address,
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

/// Decommit pages by mapping `PROT_NONE` over them (releases physical memory).
pub fn decommit(address: *mut u8, size: usize) -> MemoryResult<()> {
    // On Linux, we can use madvise(MADV_DONTNEED) to release pages.
    // On macOS, re-mmap with MAP_FIXED to release.
    #[cfg(target_os = "linux")]
    {
        // SAFETY: address is within a valid mmap'd region.
        let ret = unsafe { libc::madvise(address.cast(), size, libc::MADV_DONTNEED) };
        if ret != 0 {
            return Err(MemoryError::Platform(format!(
                "madvise DONTNEED failed at {:?}: {}",
                address,
                std::io::Error::last_os_error()
            )));
        }

        // Also set PROT_NONE to prevent access.
        let ret = unsafe { libc::mprotect(address.cast(), size, libc::PROT_NONE) };
        if ret != 0 {
            return Err(MemoryError::Platform(format!(
                "mprotect decommit failed at {:?}: {}",
                address,
                std::io::Error::last_os_error()
            )));
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        // SAFETY: MAP_FIXED over existing mapping replaces pages.
        let ptr = unsafe {
            libc::mmap(
                address.cast(),
                size,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(MemoryError::Platform(format!(
                "mmap decommit failed at {:?}: {}",
                address,
                std::io::Error::last_os_error()
            )));
        }
    }

    Ok(())
}

/// Change memory protection.
pub fn reprotect(address: *mut u8, size: usize, permission: MemoryPermission) -> MemoryResult<()> {
    let prot = to_mmap_prot(permission);

    // SAFETY: address is within a valid mmap'd region.
    let ret = unsafe { libc::mprotect(address.cast(), size, prot) };
    if ret != 0 {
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
/// The caller must ensure that `address` was returned by a prior mmap call
/// and `size` matches the original allocation.
pub unsafe fn free(address: *mut u8, size: usize) -> MemoryResult<()> {
    // SAFETY: caller guarantees address/size are valid.
    let ret = unsafe { libc::munmap(address.cast(), size) };
    if ret != 0 {
        return Err(MemoryError::Platform(format!(
            "munmap failed at {:?}: {}",
            address,
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

/// Get the OS page size.
#[must_use]
pub fn get_page_size() -> usize {
    // SAFETY: sysconf with _SC_PAGESIZE is always valid.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    if size > 0 { size as usize } else { 4096 }
}
