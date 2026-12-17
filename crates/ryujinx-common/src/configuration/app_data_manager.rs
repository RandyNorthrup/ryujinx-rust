// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Application data directory management.
//!
//! Corresponds to C# `Ryujinx.Common.Configuration.AppDataManager`.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Launch mode determining where configuration and data are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum LaunchMode {
    /// Store data under the user's profile directory.
    #[default]
    UserProfile,
    /// Store data next to the executable (portable mode).
    Portable,
    /// Store data in a custom directory.
    Custom,
}

/// Manages paths for application data, saves, NAND, keys, etc.
pub struct AppDataManager {
    base_dir: PathBuf,
    mode: LaunchMode,
}

static INSTANCE: OnceLock<AppDataManager> = OnceLock::new();

impl AppDataManager {
    /// Initialise the global instance.  Should be called once at startup.
    ///
    /// Returns `false` if already initialised.
    pub fn initialize(base_dir: PathBuf, mode: LaunchMode) -> bool {
        INSTANCE.set(Self { base_dir, mode }).is_ok()
    }

    /// Get the global instance.
    ///
    /// # Panics
    ///
    /// Panics if `initialize` has not been called.
    #[must_use]
    pub fn instance() -> &'static Self {
        INSTANCE.get().expect("AppDataManager not initialized")
    }

    /// The base data directory.
    #[must_use]
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// The resolved launch mode.
    #[must_use]
    pub const fn mode(&self) -> LaunchMode {
        self.mode
    }

    /// Games directory.
    #[must_use]
    pub fn games_dir(&self) -> PathBuf {
        self.base_dir.join("games")
    }

    /// Profiles directory.
    #[must_use]
    pub fn profiles_dir(&self) -> PathBuf {
        self.base_dir.join("profiles")
    }

    /// Keys directory.
    #[must_use]
    pub fn keys_dir(&self) -> PathBuf {
        self.base_dir.join("system")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths() {
        let mgr = AppDataManager {
            base_dir: PathBuf::from("/tmp/ryujinx"),
            mode: LaunchMode::Portable,
        };
        assert_eq!(mgr.games_dir(), PathBuf::from("/tmp/ryujinx/games"));
        assert_eq!(mgr.keys_dir(), PathBuf::from("/tmp/ryujinx/system"));
        assert_eq!(mgr.mode(), LaunchMode::Portable);
    }
}
