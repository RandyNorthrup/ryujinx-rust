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

    /// Whether this pending sync action backs a CPU-readback resource.
    ///
    /// Flushing the active GPU command buffer asynchronously at sync creation
    /// lets the GPU finish `external_flush` readbacks in parallel with later
    /// frame recording instead of stalling the CPU behind unrelated draws.
    fn prefers_strict_sync(&self) -> bool {
        false
    }

    /// Upgrade and hand over the backing [`crate::memory::Buffer`] if live.
    ///
    /// Lets `GpuContext::create_host_sync_if_needed` coalesce all buffer
    /// post-sync reprotects into one shared `ReprotectBatch`. Returning
    /// `Some(buf)` runs `buf` in the batched buffer post-sync pass and removes
    /// this action; returning `None` falls back to [`Self::sync_action`]
    /// (which also cleans up dropped weak buffer handles).
    fn take_buffer_for_batch(&mut self) -> Option<std::sync::Arc<crate::memory::Buffer>> {
        None
    }
}
