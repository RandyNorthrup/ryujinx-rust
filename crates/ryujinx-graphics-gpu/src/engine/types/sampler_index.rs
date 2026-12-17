// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Sampler pool indexing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SamplerIndex {
    /// Sampler index is independent from the texture index.
    Independently = 0,
    /// Sampler index is derived from the texture handle.
    ViaHeaderIndex = 1,
}
