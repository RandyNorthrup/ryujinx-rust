// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Sampler texture mipmap level filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SamplerMipFilter {
    /// No mipmap filtering.
    None = 1,
    /// Nearest mipmap level.
    Nearest = 2,
    /// Linear mipmap interpolation.
    Linear = 3,
}
