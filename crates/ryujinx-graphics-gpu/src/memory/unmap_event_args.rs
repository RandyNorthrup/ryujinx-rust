// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Event arguments for a GPU memory unmap operation.
pub struct UnmapEventArgs {
    /// Unmapped address.
    pub address: u64,
    /// Size of the unmapped region.
    pub size: u64,
    /// Remap actions to execute after unmap.
    pub remap_actions: Vec<Box<dyn FnOnce() + Send>>,
}

impl UnmapEventArgs {
    /// Creates new unmap event arguments.
    #[must_use]
    pub fn new(address: u64, size: u64) -> Self {
        Self {
            address,
            size,
            remap_actions: Vec::new(),
        }
    }

    /// Adds a remap action to run after unmap.
    pub fn add_remap_action(&mut self, action: impl FnOnce() + Send + 'static) {
        self.remap_actions.push(Box::new(action));
    }
}
