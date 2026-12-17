// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Reduction filter for texture minification linear filtering.
///
/// This feature is only supported on NVIDIA GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReductionFilter {
    /// Average of samples.
    Average = 0,
    /// Minimum of samples.
    Minimum = 1,
    /// Maximum of samples.
    Maximum = 2,
}
