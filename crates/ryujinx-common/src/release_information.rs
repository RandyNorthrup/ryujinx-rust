// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Build and release metadata.
//!
//! Corresponds to C# `Ryujinx.Common.ReleaseInformation`.
//!
//! In CI, these constants are replaced with actual values via build scripts
//! or compile-time env vars.

/// Build version string (set by CI via `RYUJINX_BUILD_VERSION` env var).
pub const BUILD_VERSION: &str = match option_env!("RYUJINX_BUILD_VERSION") {
    Some(v) => v,
    None => "0.0.0-dev",
};

/// Git commit hash (set by CI via `RYUJINX_BUILD_GIT_HASH` env var).
pub const BUILD_GIT_HASH: &str = match option_env!("RYUJINX_BUILD_GIT_HASH") {
    Some(v) => v,
    None => "unknown",
};

/// Release channel (set by CI via `RYUJINX_RELEASE_CHANNEL` env var).
pub const RELEASE_CHANNEL: &str = match option_env!("RYUJINX_RELEASE_CHANNEL") {
    Some(v) => v,
    None => "dev",
};

/// Aggregate release information.
pub struct ReleaseInformation;

impl ReleaseInformation {
    /// Whether the build was produced by CI (all fields filled in).
    #[must_use]
    pub const fn is_valid() -> bool {
        option_env!("RYUJINX_BUILD_VERSION").is_some()
            && option_env!("RYUJINX_BUILD_GIT_HASH").is_some()
    }

    /// Whether this is a canary (nightly) build.
    #[must_use]
    pub fn is_canary_build() -> bool {
        RELEASE_CHANNEL == "canary"
    }

    /// Whether this is a release build.
    #[must_use]
    pub fn is_release_build() -> bool {
        RELEASE_CHANNEL == "release"
    }

    /// Build version string.
    #[must_use]
    pub const fn version() -> &'static str {
        BUILD_VERSION
    }

    /// Git hash.
    #[must_use]
    pub const fn git_hash() -> &'static str {
        BUILD_GIT_HASH
    }

    /// Release channel name.
    #[must_use]
    pub const fn channel() -> &'static str {
        RELEASE_CHANNEL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dev_defaults() {
        // In test builds without CI env, we get dev defaults.
        assert_eq!(ReleaseInformation::version(), "0.0.0-dev");
        assert_eq!(ReleaseInformation::git_hash(), "unknown");
        assert!(!ReleaseInformation::is_canary_build());
        assert!(!ReleaseInformation::is_release_build());
    }

    #[test]
    fn is_valid_without_ci() {
        // Without CI env vars, is_valid should be false
        assert!(!ReleaseInformation::is_valid());
    }

    #[test]
    fn channel_is_dev() {
        assert_eq!(ReleaseInformation::channel(), "dev");
    }
}
