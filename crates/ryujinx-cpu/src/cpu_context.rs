// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CPU engine and context traits.
//!
//! Mirrors the C# `ICpuEngine` and `ICpuContext` interfaces.
//! These are the top-level abstractions through which the HLE layer
//! drives guest code execution.

use crate::exception_callbacks::ExceptionCallbacks;
use crate::execution_context::ExecutionContext;

/// CPU engine factory -- creates CPU contexts for address spaces.
///
/// Mirrors the C# `ICpuEngine` interface.
pub trait CpuEngine: Send + Sync {
    /// The concrete CPU context type produced by this engine.
    type Context: CpuContext;

    /// Create a new CPU context for an address space.
    ///
    /// # Arguments
    /// * `for_64_bit` -- whether the context will run `AArch64` (`true`) or
    ///   `AArch32` (`false`) code.
    fn create_cpu_context(&self, for_64_bit: bool) -> Self::Context;
}

/// CPU context -- manages execution of guest code within an address space.
///
/// A single context can be shared by multiple threads (each with its own
/// [`ExecutionContext`]).
///
/// Mirrors the C# `ICpuContext` interface.
pub trait CpuContext: Send + Sync {
    /// The concrete execution context type.
    type ExecCtx: ExecutionContext;

    /// Create a new per-thread execution context with the given exception
    /// handlers.
    fn create_execution_context(&self, callbacks: ExceptionCallbacks) -> Self::ExecCtx;

    /// Start executing guest code at `address` using the given execution
    /// context.
    ///
    /// This blocks until [`ExecutionContext::stop_running`] is called on the
    /// context.
    fn execute(&self, context: &mut Self::ExecCtx, address: u64);

    /// Invalidate the instruction cache for a guest memory region.
    ///
    /// Must be called when host code (not guest self-modifying code) writes
    /// to guest code memory so the JIT can discard stale translations.
    fn invalidate_cache_region(&self, address: u64, size: u64);

    /// Load previously cached translations from disk.
    fn load_disk_cache(
        &self,
        title_id: &str,
        display_version: &str,
        enabled: bool,
        cache_selector: &str,
    ) -> Box<dyn DiskCacheLoadState>;

    /// Notify the engine that guest code has been loaded into the given range.
    fn prepare_code_range(&self, address: u64, size: u64);
}

/// Disk cache load progress and cancellation.
///
/// Mirrors the C# `IDiskCacheLoadState` interface.
pub trait DiskCacheLoadState: Send + Sync {
    /// Cancel the disk cache load process.
    fn cancel(&self);
}

/// Load state for disk cache operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadState {
    /// Cache not loaded.
    Unloaded,
    /// Cache load in progress.
    Loading,
    /// Cache fully loaded.
    Loaded,
}

/// Dummy disk cache load state that does nothing.
pub struct DummyDiskCacheLoadState;

impl DiskCacheLoadState for DummyDiskCacheLoadState {
    fn cancel(&self) {}
}
