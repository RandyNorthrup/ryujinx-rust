// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Dirty hack definitions.
//!
//! Some games require behaviour workarounds that deviate from correct
//! emulation.  These are tracked here.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Known dirty hacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DirtyHack {
    /// Xenoblade Chronicles: definitive edition shadow fix.
    Xc2Menu,
    /// Shader compilation workaround.
    ShaderCompilationThreadSleep,
}

/// A dirty hack with its associated parameter value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnabledDirtyHack {
    /// Which hack.
    pub hack: DirtyHack,
    /// Parameter value (interpretation depends on the hack).
    pub value: i32,
}

/// Collection of all enabled dirty hacks for a title.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DirtyHacks {
    /// Map of hack -> parameter value.
    pub hacks: HashMap<DirtyHack, i32>,
}

impl DirtyHacks {
    /// Check if a hack is enabled.
    #[must_use]
    pub fn is_enabled(&self, hack: DirtyHack) -> bool {
        self.hacks.contains_key(&hack)
    }

    /// Get the parameter value for a hack.
    #[must_use]
    pub fn get_value(&self, hack: DirtyHack) -> Option<i32> {
        self.hacks.get(&hack).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_hacks_ops() {
        let mut dh = DirtyHacks::default();
        dh.hacks.insert(DirtyHack::Xc2Menu, 1);
        assert!(dh.is_enabled(DirtyHack::Xc2Menu));
        assert!(!dh.is_enabled(DirtyHack::ShaderCompilationThreadSleep));
        assert_eq!(dh.get_value(DirtyHack::Xc2Menu), Some(1));
    }
}
