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
pub use synchronization_manager::{MAX_HARDWARE_SYNCPOINTS, SynchronizationManager};
pub use syncpoint::Syncpoint;
pub use syncpoint_waiter_handle::SyncpointWaiterHandle;
