// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader cache loading state.

/// Shader cache loading states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderCacheState {
    /// Shader cache started loading.
    Start,
    /// Shader cache is loading.
    Loading,
    /// Shader cache is written to disk.
    Packaging,
    /// Shader cache finished loading.
    Loaded,
}
