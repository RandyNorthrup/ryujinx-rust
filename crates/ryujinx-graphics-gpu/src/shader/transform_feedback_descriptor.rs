// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Transform feedback descriptor.
#[derive(Debug, Clone, Copy)]
pub struct TransformFeedbackDescriptor {
    /// Index of the transform feedback buffer.
    pub buffer_index: i32,
    /// Bytes consumed per vertex.
    pub stride: i32,
    /// Number of varyings written into the buffer.
    pub varying_count: i32,
    /// Location of varyings (each byte is one location). Up to 128 bytes.
    pub varying_locations: [u32; 32],
}

impl TransformFeedbackDescriptor {
    /// Creates a new transform feedback descriptor.
    #[must_use]
    pub const fn new(
        buffer_index: i32,
        stride: i32,
        varying_count: i32,
        varying_locations: [u32; 32],
    ) -> Self {
        Self {
            buffer_index,
            stride,
            varying_count,
            varying_locations,
        }
    }

    /// Returns the varying locations as a byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        let bytes: &[u8] = bytemuck_from_u32_slice(&self.varying_locations);
        let len = (self.varying_count as usize).min(128);
        &bytes[..len]
    }
}

/// Reinterprets a `&[u32]` slice as `&[u8]`.
const fn bytemuck_from_u32_slice(data: &[u32; 32]) -> &[u8] {
    // SAFETY: u32 -> u8 is always safe for reads; 32 * 4 = 128 bytes.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), 128) }
}
