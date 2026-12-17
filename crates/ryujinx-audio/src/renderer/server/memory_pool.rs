// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Server-side memory-pool state. Port of C# `Server/MemoryPool/MemoryPoolInfo`
//! + the attach/detach logic of `Server/MemoryPool/PoolMapper.Update`.
//!
//! A memory pool maps a guest CPU address range so the renderer can read its
//! sample data. The guest drives attach/detach through the per-pool update
//! parameter; this tracks the resulting server-side state and validates the
//! requests. (Address translation itself goes through the
//! [`AudioMemoryManager`](crate::integration::AudioMemoryManager), so a
//! successful attach is bookkeeping rather than a host mapping.)

use crate::renderer::parameter::{MemoryPoolInParameter, MemoryPoolOutStatus, MemoryPoolUserState};

/// The page size guest memory-pool mappings must be aligned to.
const PAGE_SIZE: u64 = 0x1000;

/// The server-side state of one memory pool. Mirrors C# `MemoryPoolInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryPoolState {
    cpu_address: u64,
    size: u64,
    state: MemoryPoolUserState,
}

impl MemoryPoolState {
    /// Creates a detached, unmapped pool.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cpu_address: 0,
            size: 0,
            state: MemoryPoolUserState::Invalid,
        }
    }

    /// The mapped guest CPU address (`0` when unmapped).
    #[must_use]
    pub const fn cpu_address(&self) -> u64 {
        self.cpu_address
    }

    /// The mapped size in bytes (`0` when unmapped).
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// The current pool state.
    #[must_use]
    pub const fn state(&self) -> MemoryPoolUserState {
        self.state
    }

    /// Whether the pool is currently attached to the renderer.
    #[must_use]
    pub fn is_attached(&self) -> bool {
        self.state == MemoryPoolUserState::Attached
    }

    /// Whether `[address, address + size)` lies entirely within this pool's
    /// mapped range (used to validate addresses referenced by voices/effects).
    #[must_use]
    pub const fn contains(&self, address: u64, size: u64) -> bool {
        address >= self.cpu_address
            && match address.checked_add(size) {
                Some(end) => end <= self.cpu_address + self.size,
                None => false,
            }
    }

    /// Applies a guest update to the pool, returning the resulting out-status,
    /// or `None` if the parameter is invalid (which aborts the whole update).
    /// Mirrors `PoolMapper.Update`.
    ///
    /// Only `RequestAttach`/`RequestDetach` change state; any other requested
    /// state is a no-op whose out-status is `Invalid` (matching the zeroed
    /// output slot upstream leaves).
    pub fn update(&mut self, parameter: &MemoryPoolInParameter) -> Option<MemoryPoolOutStatus> {
        let requested = parameter.state;
        if requested != MemoryPoolUserState::RequestAttach
            && requested != MemoryPoolUserState::RequestDetach
        {
            return Some(MemoryPoolOutStatus {
                state: MemoryPoolUserState::Invalid,
            });
        }

        // Both attach and detach require a non-zero, page-aligned range.
        if parameter.cpu_address == 0
            || parameter.cpu_address % PAGE_SIZE != 0
            || parameter.size == 0
            || parameter.size % PAGE_SIZE != 0
        {
            return None;
        }

        let state = if requested == MemoryPoolUserState::RequestAttach {
            self.cpu_address = parameter.cpu_address;
            self.size = parameter.size;
            MemoryPoolUserState::Attached
        } else {
            // Detach must match the currently mapped range.
            if self.cpu_address != parameter.cpu_address || self.size != parameter.size {
                return None;
            }
            MemoryPoolUserState::Detached
        };
        self.state = state;
        Some(MemoryPoolOutStatus { state })
    }
}

#[cfg(test)]
mod tests {
    use super::MemoryPoolState;
    use crate::renderer::parameter::{MemoryPoolInParameter, MemoryPoolUserState};

    fn attach_param(address: u64, size: u64) -> MemoryPoolInParameter {
        MemoryPoolInParameter {
            cpu_address: address,
            size,
            state: MemoryPoolUserState::RequestAttach,
        }
    }

    #[test]
    fn attach_then_detach_round_trip() {
        let mut pool = MemoryPoolState::new();
        assert!(!pool.is_attached());

        let status = pool.update(&attach_param(0x1000, 0x2000)).unwrap();
        assert_eq!(status.state, MemoryPoolUserState::Attached);
        assert!(pool.is_attached());
        assert_eq!(pool.cpu_address(), 0x1000);
        assert_eq!(pool.size(), 0x2000);
        assert!(pool.contains(0x1500, 0x100));
        assert!(!pool.contains(0x1500, 0x4000)); // runs off the end

        let detach = MemoryPoolInParameter {
            cpu_address: 0x1000,
            size: 0x2000,
            state: MemoryPoolUserState::RequestDetach,
        };
        let status = pool.update(&detach).unwrap();
        assert_eq!(status.state, MemoryPoolUserState::Detached);
        assert!(!pool.is_attached());
    }

    #[test]
    fn rejects_unaligned_or_zero_ranges() {
        let mut pool = MemoryPoolState::new();
        assert_eq!(pool.update(&attach_param(0x1001, 0x2000)), None); // unaligned addr
        assert_eq!(pool.update(&attach_param(0x1000, 0x2001)), None); // unaligned size
        assert_eq!(pool.update(&attach_param(0, 0x2000)), None); // zero addr
        assert_eq!(pool.update(&attach_param(0x1000, 0)), None); // zero size
    }

    #[test]
    fn detach_must_match_the_mapped_range() {
        let mut pool = MemoryPoolState::new();
        pool.update(&attach_param(0x1000, 0x2000)).unwrap();
        let bad_detach = MemoryPoolInParameter {
            cpu_address: 0x1000,
            size: 0x4000, // wrong size
            state: MemoryPoolUserState::RequestDetach,
        };
        assert_eq!(pool.update(&bad_detach), None);
    }

    #[test]
    fn non_request_states_are_noops_returning_invalid() {
        let mut pool = MemoryPoolState::new();
        pool.update(&attach_param(0x1000, 0x2000)).unwrap();
        // The guest reporting "Attached" (not a request) leaves the pool as-is.
        let noop = MemoryPoolInParameter {
            cpu_address: 0x1000,
            size: 0x2000,
            state: MemoryPoolUserState::Attached,
        };
        let status = pool.update(&noop).unwrap();
        assert_eq!(status.state, MemoryPoolUserState::Invalid);
        assert!(pool.is_attached()); // unchanged
    }
}
