// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CPU execution context, address spaces, and signal handling.
//!
//! This crate corresponds to C# `Ryujinx.Cpu`. It provides:
//! - CPU engine and context traits ([`CpuEngine`], [`CpuContext`])
//! - Per-thread execution context trait ([`ExecutionContext`])
//! - Tracked virtual memory manager trait ([`VirtualMemoryManagerTracked`])
//! - Exception callback types ([`ExceptionCallbacks`])
//! - Timer/counter abstraction ([`TickSource`], [`DefaultTickSource`])
//! - Guest memory access helpers ([`memory_helper`])
//! - A guest-fault signal handler ([`guest_fault`]) that reports guest null /
//!   out-of-bounds dereferences instead of crashing the host opaquely
//! - Disk cache state ([`LoadState`], [`DiskCacheLoadState`])
//!
//! Concrete JIT implementations will be added in later milestones.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// Tick/counter arithmetic converts between fixed-width integer and float time
// representations; the resulting truncating/precision casts are intentional.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss)]
// Note: unsafe_code is allowed in this crate for FFI / low-level ops.
// Individual modules should use #![deny(unsafe_code)] where possible.

mod cpu_context;
mod exception_callbacks;
mod execution_context;
mod flat_address_space;
mod guest_address_space;
mod guest_context;
pub mod guest_fault;
mod host_mapped;
pub mod memory_helper;
mod preemptive;
mod tick_source;
mod virtual_memory_manager_tracked;

pub use cpu_context::{
    CpuContext, CpuEngine, DiskCacheLoadState, DummyDiskCacheLoadState, LoadState,
};
pub use exception_callbacks::{ExceptionCallback, ExceptionCallbackNoArgs, ExceptionCallbacks};
pub use execution_context::ExecutionContext;
pub use flat_address_space::FlatAddressSpace;
pub use guest_address_space::GuestAddressSpace;
pub use guest_context::NativeGuestContext;
pub use host_mapped::{
    GuestMemoryView, HostMappedAddressSpace, HostSharedMemoryView, MappingObserver,
};
pub use preemptive::{GuestThreadSpec, run_guest_threads};
pub use tick_source::{DefaultTickSource, REALITY_TICK_SCALAR, TickSource};
pub use virtual_memory_manager_tracked::VirtualMemoryManagerTracked;

#[cfg(test)]
mod tests {
    #[test]
    fn crate_loads() {
        // Placeholder: verifies the crate compiles and links.
    }
}
