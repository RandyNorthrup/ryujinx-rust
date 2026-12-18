// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A compiled (translated) guest function, ready for execution.
//!
//! Wraps the JIT-compiled function pointer together with metadata used
//! by the translator to decide on re-compilation and cache management.

use super::guest_function::GuestFunction;
use std::sync::atomic::{AtomicU32, Ordering};

/// Wrapper function type used by the dispatcher.
///
/// Takes the native context pointer and the target guest address, and
/// returns the next dispatch address (or 0 to exit).
pub type WrapperFunction = unsafe extern "C" fn(*mut u8, u64) -> u64;

/// A translated guest function with its metadata.
pub struct TranslatedFunction {
    /// The compiled guest function (prevents the backing memory from being freed).
    func: GuestFunction,
    /// Raw function pointer for direct calls.
    func_pointer: *const u8,
    /// Emitted native machine code size in bytes (for on-disk PPTC caching).
    code_size: u32,
    /// Number of times this function has been called (used for tier-up decisions).
    call_counter: AtomicU32,
    /// Lowest guest code address covered by this function (may be `< entry` for backward branches).
    guest_start: u64,
    /// Size of the guest code region in bytes (`guest_end - guest_start`).
    guest_size: u64,
    /// Whether this was compiled with high-quality code generation.
    high_cq: bool,
}

// SAFETY: The function pointer is valid across threads; the call counter
// uses atomic operations. The JIT memory backing is not freed while
// TranslatedFunction exists.
unsafe impl Send for TranslatedFunction {}
// SAFETY: All mutable state (call_counter) is accessed atomically.
unsafe impl Sync for TranslatedFunction {}

impl TranslatedFunction {
    /// Create a new translated function.
    pub fn new(
        func: GuestFunction,
        func_pointer: *const u8,
        guest_size: u64,
        high_cq: bool,
    ) -> Self {
        Self::with_code_size(func, func_pointer, 0, guest_size, high_cq)
    }

    /// Create a new translated function recording its native machine-code size
    /// for on-disk PPTC serialization.
    pub fn with_code_size(
        func: GuestFunction,
        func_pointer: *const u8,
        code_size: u32,
        guest_size: u64,
        high_cq: bool,
    ) -> Self {
        Self::with_code_span(func, func_pointer, code_size, 0, guest_size, high_cq)
    }

    /// Create a new translated function recording both its exact guest span
    /// `[guest_start, guest_start + guest_size)` (for accurate self-modifying
    /// code invalidation across backward branches) and native machine-code size.
    pub fn with_code_span(
        func: GuestFunction,
        func_pointer: *const u8,
        code_size: u32,
        guest_start: u64,
        guest_size: u64,
        high_cq: bool,
    ) -> Self {
        Self {
            func,
            func_pointer,
            code_size,
            call_counter: AtomicU32::new(0),
            guest_start,
            guest_size,
            high_cq,
        }
    }

    /// Lowest guest address covered by this translated function (`0` if unknown/PPTC-loaded).
    #[must_use]
    pub const fn guest_start(&self) -> u64 {
        self.guest_start
    }

    /// Raw native machine code bytes in the JIT cache (empty if `code_size == 0`).
    #[must_use]
    pub const fn code_bytes(&self) -> &[u8] {
        let len = self.code_size as usize;
        if len == 0 || self.func_pointer.is_null() {
            return &[];
        }
        // SAFETY: `func_pointer` points to `code_size` initialized bytes in
        // `JitCache` which outlives `TranslatedFunction`.
        unsafe { std::slice::from_raw_parts(self.func_pointer, len) }
    }

    /// Compiled guest function pointer.
    #[must_use]
    pub const fn func(&self) -> GuestFunction {
        self.func
    }

    /// Raw host function pointer.
    pub const fn func_pointer(&self) -> *const u8 {
        self.func_pointer
    }

    /// Current call count.
    pub fn call_count(&self) -> u32 {
        self.call_counter.load(Ordering::Relaxed)
    }

    /// Increment the call counter by one and return the new value.
    pub fn increment_call_count(&self) -> u32 {
        self.call_counter.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Size of the original guest code in bytes.
    pub const fn guest_size(&self) -> u64 {
        self.guest_size
    }

    /// Whether this function was compiled with high-quality codegen.
    pub const fn high_cq(&self) -> bool {
        self.high_cq
    }

    /// Execute the translated function directly.
    ///
    /// # Safety
    ///
    /// `native_ctx_ptr` must point to a valid `NativeContext` storage block.
    pub unsafe fn execute(&self, native_ctx_ptr: *mut u8) -> u64 {
        // SAFETY: Caller guarantees the context pointer is valid.
        unsafe { (self.func)(native_ctx_ptr) }
    }

    /// Execute the translated function through a wrapper/dispatcher.
    ///
    /// # Safety
    ///
    /// `native_ctx_ptr` must point to a valid `NativeContext` storage block.
    /// `dispatcher` must be a valid wrapper function.
    pub unsafe fn execute_with_dispatcher(
        &self,
        dispatcher: WrapperFunction,
        native_ctx_ptr: *mut u8,
    ) -> u64 {
        // SAFETY: Caller guarantees both function pointers and context are valid.
        unsafe { dispatcher(native_ctx_ptr, self.func_pointer as u64) }
    }
}
