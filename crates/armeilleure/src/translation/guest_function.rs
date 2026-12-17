// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Guest function pointer types and re-jit request types.
//!
//! These are the basic building blocks used by the translator cache and
//! background re-jit queue.

use crate::state::ExecutionMode;

/// Type alias for a compiled guest function entry point.
///
/// The function takes a raw pointer to the native CPU context and returns
/// the guest address to resume execution at (or 0 for exit).
///
/// On `x86_64` (including Windows), guest functions use the `sysv64` calling
/// convention (`CallConv::SystemV`), which treats all `XMM0..XMM15` registers
/// as caller-saved and avoids saving/restoring 160 bytes of `XMM6..XMM15` +
/// `RSI`/`RDI` across every guest call/return boundary on Windows x64.
///
/// In the C# source this was `delegate ulong GuestFunction(nint nativeContextPtr)`.
#[cfg(target_arch = "x86_64")]
pub type GuestFunction = unsafe extern "sysv64" fn(*mut u8) -> u64;

/// Type alias for a compiled guest function entry point on non-`x86_64` hosts.
#[cfg(not(target_arch = "x86_64"))]
pub type GuestFunction = unsafe extern "C" fn(*mut u8) -> u64;

/// A request to re-compile a guest function at higher optimization quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RejitRequest {
    /// Guest address of the function to re-compile.
    pub address: u64,
    /// Execution mode (`AArch32` Arm / Thumb / `AArch64`).
    pub mode: ExecutionMode,
}

impl RejitRequest {
    /// Create a new re-jit request.
    #[must_use]
    pub const fn new(address: u64, mode: ExecutionMode) -> Self {
        Self { address, mode }
    }
}

/// Wrapper around a host function pointer for delegate/intrinsic dispatch.
///
/// In the C# source this held a `nint FuncPtr`. Here we store a raw pointer.
#[derive(Debug, Clone, Copy)]
pub struct DelegateInfo {
    /// Host function pointer.
    func_ptr: *const u8,
}

impl DelegateInfo {
    /// Create a new delegate info with the given function pointer.
    ///
    /// # Safety
    ///
    /// The caller must ensure `func_ptr` points to a valid function with
    /// the expected calling convention for the lifetime of this value.
    #[must_use]
    pub const fn new(func_ptr: *const u8) -> Self {
        Self { func_ptr }
    }

    /// The raw function pointer.
    #[must_use]
    pub const fn func_ptr(self) -> *const u8 {
        self.func_ptr
    }
}

// SAFETY: DelegateInfo holds a function pointer that does not alias mutable
// state; sharing across threads is safe.
unsafe impl Send for DelegateInfo {}
// SAFETY: Immutable access to a function pointer is safe from any thread.
unsafe impl Sync for DelegateInfo {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejit_request_roundtrip() {
        let req = RejitRequest::new(0x1234_5678, ExecutionMode::Aarch64);
        assert_eq!(req.address, 0x1234_5678);
        assert_eq!(req.mode, ExecutionMode::Aarch64);
    }

    #[test]
    fn delegate_info_stores_pointer() {
        let dummy: u8 = 42;
        let info = DelegateInfo::new(std::ptr::addr_of!(dummy));
        assert!(!info.func_ptr().is_null());
    }
}
