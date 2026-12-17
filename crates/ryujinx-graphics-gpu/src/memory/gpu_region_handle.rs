// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU region handle -- tracking handle for a region of GPU VA,
//! backed by one or more CPU VA region handles.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.GpuRegionHandle`.

use std::sync::Arc;

use ryujinx_memory::tracking::RegionHandle;

/// A tracking handle for a GPU VA region, represented by one or more
/// CPU VA `RegionHandle` instances.
///
/// Dirty state is the logical OR of all child handles. All operations
/// (register, reprotect, force dirty) are broadcast to every child.
pub struct GpuRegionHandle {
    /// Child CPU region handles that cover this GPU VA range.
    cpu_region_handles: Vec<RegionHandle>,
}

impl GpuRegionHandle {
    /// Create a new GPU region handle from multiple CPU region handles.
    #[must_use]
    pub const fn new(cpu_region_handles: Vec<RegionHandle>) -> Self {
        Self { cpu_region_handles }
    }

    /// Whether any child handle is dirty.
    #[must_use]
    pub fn dirty(&self) -> bool {
        self.cpu_region_handles
            .iter()
            .any(ryujinx_memory::tracking::RegionHandle::dirty)
    }

    /// Register an action to perform when tracked region is read or written.
    /// Action is broadcast to all child handles via shared Arc.
    pub fn register_action(&self, action: Arc<dyn Fn(u64, u64) + Send + Sync>) {
        for handle in &self.cpu_region_handles {
            let action = action.clone();
            handle.register_action(Box::new(move |addr, size| action(addr, size)));
        }
    }

    /// Register a precise action for exact address/size access.
    /// If action returns true, read/write tracking are skipped.
    pub fn register_precise_action(
        &self,
        action: Arc<dyn Fn(u64, u64, bool) -> bool + Send + Sync>,
    ) {
        for handle in &self.cpu_region_handles {
            let action = action.clone();
            handle.register_precise_action(Box::new(move |addr, size, write| {
                action(addr, size, write)
            }));
        }
    }

    /// Consume dirty flag and reprotect so it can trigger on next write.
    pub fn reprotect(&self, as_dirty: bool) {
        for handle in &self.cpu_region_handles {
            handle.reprotect(as_dirty);
        }
    }

    /// Force all child handles dirty without reprotecting.
    pub fn force_dirty(&self) {
        for handle in &self.cpu_region_handles {
            handle.force_dirty();
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ryujinx_memory::tracking::RegionFlags;
    use ryujinx_memory::tracking::test_helpers::make_test_tracking;

    fn make_handle(address: u64, size: u64) -> RegionHandle {
        let tracking = make_test_tracking();
        tracking.begin_tracking(address, size, 0, RegionFlags::NONE)
    }

    #[test]
    fn empty_handle_not_dirty() {
        let handle = GpuRegionHandle::new(Vec::new());
        assert!(!handle.dirty());
    }

    #[test]
    fn single_child_dirty() {
        let child = make_handle(0x1000, 0x1000);
        child.force_dirty();
        let gpu_handle = GpuRegionHandle::new(vec![child]);
        assert!(gpu_handle.dirty());
    }

    #[test]
    fn reprotect_clears_dirty() {
        let child = make_handle(0x1000, 0x1000);
        child.force_dirty();
        let gpu_handle = GpuRegionHandle::new(vec![child]);
        assert!(gpu_handle.dirty());
        gpu_handle.reprotect(false);
        assert!(!gpu_handle.dirty());
    }

    #[test]
    fn force_dirty_sets_all() {
        let h1 = make_handle(0x1000, 0x1000);
        let h2 = make_handle(0x2000, 0x1000);
        h1.reprotect(false);
        h2.reprotect(false);
        let gpu_handle = GpuRegionHandle::new(vec![h1, h2]);
        assert!(!gpu_handle.dirty());
        gpu_handle.force_dirty();
        assert!(gpu_handle.dirty());
    }

    #[test]
    fn multiple_children_any_dirty() {
        let h1 = make_handle(0x1000, 0x1000);
        let h2 = make_handle(0x2000, 0x1000);
        h1.reprotect(false);
        // h2 starts dirty by default (from tracking)
        h2.force_dirty();
        let gpu_handle = GpuRegionHandle::new(vec![h1, h2]);
        assert!(gpu_handle.dirty());
    }
}
