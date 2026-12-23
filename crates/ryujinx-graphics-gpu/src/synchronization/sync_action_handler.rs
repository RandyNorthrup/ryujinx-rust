// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Interface for objects that can be registered for a sync action.
pub trait SyncActionHandler {
    /// Action performed when a synchronizing action is reached after modification.
    ///
    /// Returns `true` if the action should be removed, `false` to keep it.
    fn sync_action(&mut self, syncpoint: bool) -> bool;

    /// Action performed immediately before sync is created.
    ///
    /// Returns `true` if the action should be removed, `false` to keep it.
    fn sync_pre_action(&mut self, _syncpoint: bool) -> bool {
        true
    }

    /// Whether this pending sync action backs a resource previously read back
    /// by the CPU (`external_flush`), so flushing the active GPU command buffer
    /// asynchronously at sync creation lets the GPU finish the readback write
    /// in parallel with subsequent frame recording instead of stalling the CPU
    /// behind an entire frame of unrelated graphics draws.
    fn prefers_strict_sync(&self) -> bool {
        false
    }
}
