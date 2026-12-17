// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A sorted entry in the JIT code cache.
//!
//! Each entry records the offset, size, and unwind info for one compiled
//! function within a cache region.

use crate::codegen::unwinding::UnwindInfo;

/// A single entry in the JIT code cache, sorted by offset.
#[derive(Debug, Clone)]
pub struct CacheEntry {
    /// Byte offset from the start of the cache region.
    offset: i32,
    /// Size of the compiled code in bytes.
    size: i32,
    /// Stack unwind information.
    unwind_info: UnwindInfo,
}

impl CacheEntry {
    /// Create a new cache entry.
    #[must_use]
    pub const fn new(offset: i32, size: i32, unwind_info: UnwindInfo) -> Self {
        Self {
            offset,
            size,
            unwind_info,
        }
    }

    /// Byte offset from the start of the cache region.
    #[must_use]
    pub const fn offset(&self) -> i32 {
        self.offset
    }

    /// Size of the compiled code in bytes.
    #[must_use]
    pub const fn size(&self) -> i32 {
        self.size
    }

    /// Stack unwind information.
    #[must_use]
    pub const fn unwind_info(&self) -> &UnwindInfo {
        &self.unwind_info
    }
}

impl PartialEq for CacheEntry {
    fn eq(&self, other: &Self) -> bool {
        self.offset == other.offset
    }
}

impl Eq for CacheEntry {}

impl PartialOrd for CacheEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CacheEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.offset.cmp(&other.offset)
    }
}
