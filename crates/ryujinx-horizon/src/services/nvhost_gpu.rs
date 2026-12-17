// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The GPU command channel -- the core of `/dev/nvhost-gpu`.
//!
//! The guest submits command-buffer entries (GPFIFO) on a channel; each submit
//! advances the channel's syncpoint, and the returned [`Fence`] lets the guest
//! wait for that work to complete. This HLE channel completes work synchronously
//! (the syncpoint is advanced immediately on submit).
//!
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Nv.NvDrvServices.NvHostGpu`.

use super::host1x::{Host1xEffect, Host1xProcessor};
use super::syncpoints::GpuSyncpoints;

/// A GPU fence: a syncpoint id and the value to wait for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Fence {
    /// The syncpoint to wait on.
    pub syncpoint_id: u32,
    /// The value the syncpoint must reach.
    pub value: u32,
}

/// A GPU command channel bound to a syncpoint.
#[derive(Debug, Default)]
pub struct GpuChannel {
    syncpoint_id: u32,
    /// Total GPFIFO entries submitted (diagnostics).
    submitted_entries: u64,
    /// Host1x FIFO command processor: parses submitted pushbuffers and decodes
    /// their semaphore/syncpoint methods (its FIFO register state is sticky
    /// across submissions, mirroring the GPU FIFO class).
    host1x: Host1xProcessor,
}

impl GpuChannel {
    /// Create a channel that advances syncpoint `syncpoint_id` on submit.
    #[must_use]
    pub fn new(syncpoint_id: u32) -> Self {
        Self {
            syncpoint_id,
            submitted_entries: 0,
            host1x: Host1xProcessor::new(),
        }
    }

    /// The channel's syncpoint id.
    #[must_use]
    pub const fn syncpoint_id(&self) -> u32 {
        self.syncpoint_id
    }

    /// Total GPFIFO entries submitted on this channel.
    #[must_use]
    pub const fn submitted_entries(&self) -> u64 {
        self.submitted_entries
    }

    /// The channel's current fence: its syncpoint id and the syncpoint's current
    /// value (without advancing it). Mirrors C# `_channelSyncpoint.UpdateValue` +
    /// `arguments.Fence = _channelSyncpoint`, used by `AllocGpfifoEx`/`Ex2` to hand
    /// the guest the channel's syncpoint so it can wait on submitted work.
    #[must_use]
    pub fn fence(&self, syncpoints: &dyn GpuSyncpoints) -> Fence {
        let value = syncpoints.read(self.syncpoint_id as usize).unwrap_or(0);
        Fence {
            syncpoint_id: self.syncpoint_id,
            value,
        }
    }

    /// Parse one submitted pushbuffer's command words, appending the decoded
    /// host1x synchronization effects (semaphore releases, syncpoint increments)
    /// to `effects`. The caller applies them against guest memory / the syncpoint
    /// set. The FIFO register state is retained across pushbuffers.
    pub fn process_pushbuffer(&mut self, words: &[i32], effects: &mut Vec<Host1xEffect>) {
        self.submitted_entries += 1;
        self.host1x.process(words, effects);
    }

    /// Increment the channel's syncpoint by `count` (the GPU-work completion
    /// fence) and return the resulting fence. Mirrors C# `SubmitGpfifo`'s
    /// `IncrementSyncpointMaxExt` for the `FenceIncrement`/`IncrementWithValue`
    /// flags. A `count` of 0 leaves the syncpoint unchanged (a non-incrementing
    /// submit returns the current value).
    pub fn increment_fence(&self, syncpoints: &dyn GpuSyncpoints, count: u32) -> Fence {
        let id = self.syncpoint_id as usize;
        let mut value = syncpoints.read(id).unwrap_or(0);
        for _ in 0..count {
            value = syncpoints.increment(id).unwrap_or(value);
        }
        Fence {
            syncpoint_id: self.syncpoint_id,
            value,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::host1x::Host1xEffect;
    use super::{Fence, GpuChannel};
    use crate::services::syncpoints::{GpuSyncpoints, LocalSyncpoints, WaitResult};

    /// Build an `IncMethod` compressed word (host1x command stream).
    fn inc_method(method: i32, count: i32) -> i32 {
        let m = u32::from_ne_bytes(method.to_ne_bytes());
        let c = u32::from_ne_bytes(count.to_ne_bytes());
        i32::from_ne_bytes(((m & 0x1FFF) | ((c & 0x1FFF) << 16) | (1u32 << 29)).to_ne_bytes())
    }

    #[test]
    fn increment_fence_advances_the_syncpoint_by_count() {
        let syncpoints = LocalSyncpoints::new();
        let channel = GpuChannel::new(4);

        // FenceIncrement-style: advance by 2.
        let fence = channel.increment_fence(&syncpoints, 2);
        assert_eq!(
            fence,
            Fence {
                syncpoint_id: 4,
                value: 2
            }
        );
        // The returned fence is immediately satisfied (synchronous HLE).
        assert_eq!(syncpoints.wait(4, fence.value), WaitResult::Signalled);

        // A non-incrementing submit returns the current value unchanged.
        let fence2 = channel.increment_fence(&syncpoints, 0);
        assert_eq!(fence2.value, 2);
    }

    #[test]
    fn process_pushbuffer_decodes_a_semaphore_release() {
        let mut channel = GpuChannel::new(1);
        let mut effects = Vec::new();
        // SemaphoreA(4)=0, B(5)=0x8000, C(6)=0x55, D(7)=Release|FourBytes.
        channel.process_pushbuffer(
            &[inc_method(4, 4), 0, 0x8000, 0x55, 2 | (1 << 24)],
            &mut effects,
        );
        assert_eq!(
            effects,
            vec![Host1xEffect::SemaphoreRelease {
                address: 0x8000,
                payload: 0x55,
                sixteen_bytes: false,
            }]
        );
        assert_eq!(channel.submitted_entries(), 1);
    }
}
