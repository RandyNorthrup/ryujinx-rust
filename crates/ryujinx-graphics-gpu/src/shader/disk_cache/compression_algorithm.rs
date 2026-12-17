// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compression algorithm for shader disk cache.

/// Compression algorithm used for shader disk cache data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CompressionAlgorithm {
    /// No compression.
    None = 0,
    /// Deflate compression.
    Deflate = 1,
    /// Brotli compression.
    Brotli = 2,
}
