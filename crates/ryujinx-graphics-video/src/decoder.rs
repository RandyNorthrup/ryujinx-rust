// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The codec-independent decoder interface. Port of C# `IDecoder`.
//!
//! A [`Decoder`] reports whether it is hardware-accelerated and allocates the
//! [`Surface`](crate::surface::Surface) its decoded frames are written into.
//! Codec-specific decode entry points (H.264, VP9, ...) are added by the
//! per-codec traits.

use crate::surface::FrameBuffer;

/// A video decoder. Port of C# `IDecoder`.
pub trait Decoder {
    /// Whether decoding runs on dedicated hardware (vs. a software codec).
    fn is_hardware_accelerated(&self) -> bool;

    /// Allocates a decode surface of `width` x `height`.
    fn create_surface(&self, width: usize, height: usize) -> FrameBuffer {
        FrameBuffer::new(width, height)
    }
}

#[cfg(test)]
mod tests {
    use super::Decoder;
    use crate::surface::Surface;

    struct SoftwareDecoder;
    impl Decoder for SoftwareDecoder {
        fn is_hardware_accelerated(&self) -> bool {
            false
        }
    }

    #[test]
    fn create_surface_matches_requested_size() {
        let decoder = SoftwareDecoder;
        assert!(!decoder.is_hardware_accelerated());
        let surface = decoder.create_surface(32, 16);
        assert_eq!((surface.width(), surface.height()), (32, 16));
    }
}
