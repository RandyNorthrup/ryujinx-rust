// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Transform feedback output descriptor.

/// Describes one output captured into a transform feedback buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransformFeedbackOutput {
    /// Whether this output is valid / in use.
    pub valid: bool,
    /// Transform feedback buffer binding index (0..3).
    pub buffer: i32,
    /// Byte offset within the buffer.
    pub offset: i32,
    /// Stride of the buffer in bytes.
    pub stride: i32,
}

impl TransformFeedbackOutput {
    /// Creates a valid transform feedback output descriptor.
    #[must_use]
    pub const fn new(buffer: i32, offset: i32, stride: i32) -> Self {
        Self {
            valid: true,
            buffer,
            offset,
            stride,
        }
    }
}
