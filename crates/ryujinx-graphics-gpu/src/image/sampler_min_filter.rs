// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Sampler texture minification filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SamplerMinFilter {
    /// Nearest-neighbor filtering.
    Nearest = 1,
    /// Linear filtering.
    Linear = 2,
}
