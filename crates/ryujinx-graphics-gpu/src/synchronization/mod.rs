// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU synchronization -- syncpoints and waiter management.

mod host_sync_flags;
mod sync_action_handler;
mod synchronization_manager;
mod syncpoint;
mod syncpoint_waiter_handle;

pub use host_sync_flags::HostSyncFlags;
pub use sync_action_handler::SyncActionHandler;
pub use synchronization_manager::{
    MAX_HARDWARE_SYNCPOINTS, SynchronizationManager, SyncpointObserver,
};
pub use syncpoint::{IncrementRun, Syncpoint, SyncpointOrigin};
pub use syncpoint_waiter_handle::SyncpointWaiterHandle;

/// Base GPU virtual address of the Tegra Orin / Switch 2 user-mode syncpoint
/// shim aperture (advertised by `NVGPU_IOCTL_CHANNEL_GET_USER_SYNCPOINT` and
/// `NVGPU_GPU_IOCTL_GET_SYNC_RO_MAP`).
pub const SYNCPT_SHIM_BASE: u64 = 0x0000_00F0_0000_0000;

/// Size of the syncpoint shim aperture (1024 syncpoints x 4 KiB pages = 4 MiB).
pub const SYNCPT_SHIM_SIZE: u64 = 0x0040_0000;

/// If `gpu_va` targets the Tegra Orin / Switch 2 syncpoint shim aperture,
/// returns the hardware syncpoint ID (`(gpu_va - SYNCPT_SHIM_BASE) >> 12`).
///
/// On Switch 2 (T239), GPU channels increment hardware syncpoints by releasing
/// a semaphore to the syncpoint shim page rather than writing legacy `SyncpointB`.
#[inline]
#[must_use]
pub const fn try_decode_syncpt_shim(gpu_va: u64) -> Option<u32> {
    if gpu_va >= SYNCPT_SHIM_BASE && gpu_va < SYNCPT_SHIM_BASE + SYNCPT_SHIM_SIZE {
        Some(((gpu_va - SYNCPT_SHIM_BASE) >> 12) as u32)
    } else {
        None
    }
}
