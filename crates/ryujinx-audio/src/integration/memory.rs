// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Guest-memory access for the audio backends. The Switch references its sample
//! data by guest address; a backend copies samples in/out through this trait.
//! Corresponds to the audio subsystem's use of C# `IVirtualMemoryManager`.

use std::sync::atomic::{AtomicU64, Ordering};

/// Reads and writes guest memory holding audio sample data.
///
/// Implemented by the HLE layer over the guest address space; backends use it to
/// fetch the samples a game queued (output) and to deliver captured samples
/// (input). All methods take `&self`: the implementor provides interior
/// synchronization (the audio thread and game thread both access guest memory).
pub trait AudioMemoryManager: Send + Sync {
    /// Reads `data.len()` bytes of guest memory starting at `address` into `data`.
    fn read(&self, address: u64, data: &mut [u8]);

    /// Writes `data` to guest memory starting at `address`.
    fn write(&self, address: u64, data: &[u8]);

    /// Resolves a guest virtual address range `[va, va + len)` to a direct host
    /// pointer inside an unprotected linear DRAM backing view along with the
    /// current mapping generation (`(host_ptr, remap_gen)`), if `[va, va + len)`
    /// maps contiguously in backing memory.
    ///
    /// Returns `None` by default for implementations without a direct linear
    /// backing view.
    fn resolve_direct_write_ptr(&self, _va: u64, _len: usize) -> Option<(usize, u64)> {
        None
    }

    /// Monotonic mapping generation incremented whenever guest virtual-to-backing
    /// mappings change. Returns `0` when direct host-backing pointers are unsupported.
    fn remap_generation(&self) -> u64 {
        0
    }

    /// Returns `(base_addr, byte_len)` of the unprotected linear host backing
    /// view backing [`Self::resolve_direct_write_ptr`], or `(0, 0)` when
    /// unsupported.
    fn direct_backing_bounds(&self) -> (usize, usize) {
        (0, 0)
    }

    /// Atomically stores `value.to_le()` with [`Ordering::Release`] directly
    /// into an 8-byte-aligned `host_ptr` previously obtained from
    /// [`Self::resolve_direct_write_ptr`], verifying `[host_ptr, host_ptr + 8)`
    /// falls within [`Self::direct_backing_bounds`].
    ///
    /// Returns `false` if direct backing bounds are unavailable, `host_ptr` is
    /// unaligned, or the write would fall outside the backing view.
    #[inline]
    fn write_direct_u64_le(&self, host_ptr: usize, value: u64) -> bool {
        let (base, size) = self.direct_backing_bounds();
        if base == 0 || size < 8 || host_ptr == 0 || (host_ptr & 7) != 0 {
            return false;
        }
        let Some(rel) = host_ptr.checked_sub(base) else {
            return false;
        };
        if rel > size - 8 {
            return false;
        }
        // SAFETY: `host_ptr` is 8-byte aligned and `[host_ptr, host_ptr + 8)`
        // falls within the live committed linear backing view advertised by
        // `direct_backing_bounds`. Callers validate `remap_generation()` before
        // calling so the resolved mapping remains live.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*std::ptr::with_exposed_provenance::<AtomicU64>(host_ptr) };
        atom.store(value.to_le(), Ordering::Release);
        true
    }
}
