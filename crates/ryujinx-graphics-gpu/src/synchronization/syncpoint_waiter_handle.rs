// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use std::sync::Arc;

/// Handle for a waiter on a syncpoint.
pub struct SyncpointWaiterHandle {
    /// Target threshold value.
    pub threshold: u32,
    /// Callback invoked when threshold is reached.
    pub callback: Arc<dyn Fn(Option<&Self>) + Send + Sync>,
}
