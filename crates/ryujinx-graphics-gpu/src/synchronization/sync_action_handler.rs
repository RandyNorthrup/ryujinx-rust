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
}
