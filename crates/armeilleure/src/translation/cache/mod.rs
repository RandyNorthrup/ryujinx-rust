// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! JIT code cache infrastructure.
//!
//! This module provides the executable memory management layer for
//! compiled guest functions:
//!
//! - [`CacheMemoryAllocator`] -- first-fit free-list allocator
//! - [`CacheEntry`] -- metadata for a cached function
//! - [`JitCache`] -- thread-safe executable code cache
//! - [`jit_cache_invalidation`] -- platform-specific icache flush

mod cache_entry;
mod cache_memory_allocator;
mod jit_cache;
pub mod jit_cache_invalidation;

pub use cache_entry::CacheEntry;
pub use cache_memory_allocator::CacheMemoryAllocator;
pub(crate) use jit_cache::CODE_ALIGNMENT;
pub use jit_cache::{JitCache, JitCacheError};
