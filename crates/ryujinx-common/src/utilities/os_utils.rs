// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Platform-specific OS utility functions.
//!
//! Corresponds to C# `Ryujinx.Common.Utilities.OsUtils`.

use std::ffi::CString;

/// Set an environment variable, bypassing any runtime caching.
///
/// On Linux this calls `libc::setenv` directly to avoid .NET-style caching
/// issues; in Rust `std::env::set_var` is uncached, but we still call the
/// libc function for consistency with native libraries that read `environ`.
///
/// # Safety
///
/// This function is safe to call, but note that modifying the environment
/// is inherently process-global and not thread-safe per POSIX. Callers
/// should ensure no other thread is concurrently iterating the environment.
///
/// # Errors
///
/// Returns an error if the key or value contains a null byte.
pub fn set_environment_variable_no_caching(key: &str, value: &str) -> crate::Result<()> {
    let c_key = CString::new(key)?;
    let c_value = CString::new(value)?;

    #[cfg(target_family = "unix")]
    {
        // SAFETY: CString guarantees nul-termination and valid pointers.
        // The overwrite flag (1) means always replace.
        let ret = unsafe { libc::setenv(c_key.as_ptr(), c_value.as_ptr(), 1) };
        if ret != 0 {
            return Err(Box::new(std::io::Error::last_os_error()));
        }
    }

    #[cfg(not(target_family = "unix"))]
    {
        let _ = (c_key, c_value);
        // SAFETY: On non-Unix we rely on Rust's std.
        // std::env::set_var is unsafe in Rust 2024 edition when called from
        // multi-threaded context, but this mirrors the C# behavior.
        unsafe {
            std::env::set_var(key, value);
        }
    }

    Ok(())
}

/// Mark the current process as core-dumpable (Linux only).
///
/// Uses `prctl(PR_SET_DUMPABLE, ...)`. On non-Linux platforms this is a no-op.
#[allow(clippy::missing_const_for_fn)]
pub fn set_core_dumpable(dumpable: bool) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: prctl with PR_SET_DUMPABLE accepts a single integer argument.
        unsafe {
            libc::prctl(libc::PR_SET_DUMPABLE, i32::from(dumpable), 0, 0, 0);
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = dumpable;
    }
}

/// Check if the current process is core-dumpable (Linux only).
///
/// Returns `false` on non-Linux platforms.
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn is_core_dumpable() -> bool {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: prctl with PR_GET_DUMPABLE takes no extra args.
        unsafe { libc::prctl(libc::PR_GET_DUMPABLE, 0, 0, 0, 0) != 0 }
    }

    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_env_var() {
        let key = "RYUJINX_TEST_OS_UTILS_12345";
        set_environment_variable_no_caching(key, "hello").unwrap();
        assert_eq!(std::env::var(key).unwrap(), "hello");
        // Clean up
        unsafe { std::env::remove_var(key) };
    }

    #[test]
    fn set_env_null_byte_fails() {
        let result = set_environment_variable_no_caching("KEY\x00BAD", "value");
        assert!(result.is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn core_dumpable_round_trip() {
        set_core_dumpable(true);
        assert!(is_core_dumpable());
        set_core_dumpable(false);
        assert!(!is_core_dumpable());
        // Restore default
        set_core_dumpable(true);
    }
}
