// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Decoded-frame surfaces. Port of C# `Ryujinx.Graphics.Video` `ISurface` /
//! `Plane` / `FrameField`.
//!
//! A [`Surface`] is a decoded YUV 4:2:0 frame: a luma (Y) plane and two
//! half-resolution chroma (U, V) planes, exposed as byte slices (the C# raw
//! `Plane` pointers become safe slices). A decoder fills a [`FrameBuffer`]; the
//! VIC reads it back to convert to the guest's pixel format.

/// The chroma sample that carries no colour.
const NEUTRAL_CHROMA: u8 = 128;

/// Whether a frame is progressive or interlaced. Port of C# `FrameField`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameField {
    /// A whole progressive frame.
    #[default]
    Progressive,
    /// An interlaced field.
    Interlaced,
}

/// A decoded YUV 4:2:0 frame surface. Port of C# `ISurface`.
pub trait Surface {
    /// Luma width in pixels.
    fn width(&self) -> usize;
    /// Luma height in pixels.
    fn height(&self) -> usize;
    /// Luma row stride in bytes.
    fn stride(&self) -> usize;
    /// Chroma width in pixels.
    fn uv_width(&self) -> usize;
    /// Chroma height in pixels.
    fn uv_height(&self) -> usize;
    /// Chroma row stride in bytes.
    fn uv_stride(&self) -> usize;
    /// Whether the frame is progressive or an interlaced field.
    fn field(&self) -> FrameField;
    /// The luma (Y) plane.
    fn y_plane(&self) -> &[u8];
    /// The first chroma (U / Cb) plane.
    fn u_plane(&self) -> &[u8];
    /// The second chroma (V / Cr) plane.
    fn v_plane(&self) -> &[u8];
}

/// A software YUV 4:2:0 frame buffer: owns tightly-packed Y/U/V planes. The
/// concrete [`Surface`] a software decoder fills and the VIC reads.
#[derive(Debug, Clone, Default)]
pub struct FrameBuffer {
    width: usize,
    height: usize,
    uv_width: usize,
    uv_height: usize,
    field: FrameField,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl FrameBuffer {
    /// Allocates a progressive YUV 4:2:0 buffer of `width` x `height` (chroma is
    /// half-resolution, rounded up; planes are tightly packed). It starts black:
    /// chroma is centred on 128, so anything a decoder leaves uncovered is not green.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        let mut frame = Self::default();
        frame.reset(width, height);
        frame
    }

    /// Turns this into the buffer [`Self::new`] would return, keeping its planes'
    /// allocations.
    pub fn reset(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
        self.uv_width = width.div_ceil(2);
        self.uv_height = height.div_ceil(2);
        self.field = FrameField::Progressive;
        self.y.clear();
        self.y.resize(width * height, 0);
        for plane in [&mut self.u, &mut self.v] {
            plane.clear();
            plane.resize(self.uv_width * self.uv_height, NEUTRAL_CHROMA);
        }
    }

    /// Sets the frame field.
    pub const fn set_field(&mut self, field: FrameField) {
        self.field = field;
    }

    /// The mutable luma plane (for a decoder to write).
    pub fn y_plane_mut(&mut self) -> &mut [u8] {
        &mut self.y
    }

    /// The mutable first chroma plane.
    pub fn u_plane_mut(&mut self) -> &mut [u8] {
        &mut self.u
    }

    /// The mutable second chroma plane.
    pub fn v_plane_mut(&mut self) -> &mut [u8] {
        &mut self.v
    }
}

impl Surface for FrameBuffer {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    fn stride(&self) -> usize {
        self.width
    }
    fn uv_width(&self) -> usize {
        self.uv_width
    }
    fn uv_height(&self) -> usize {
        self.uv_height
    }
    fn uv_stride(&self) -> usize {
        self.uv_width
    }
    fn field(&self) -> FrameField {
        self.field
    }
    fn y_plane(&self) -> &[u8] {
        &self.y
    }
    fn u_plane(&self) -> &[u8] {
        &self.u
    }
    fn v_plane(&self) -> &[u8] {
        &self.v
    }
}

#[cfg(test)]
mod tests {
    use super::{FrameBuffer, FrameField, Surface};

    #[test]
    fn yuv420_dimensions_and_planes() {
        let mut frame = FrameBuffer::new(64, 48);
        assert_eq!((frame.width(), frame.height()), (64, 48));
        assert_eq!(frame.stride(), 64);
        assert_eq!((frame.uv_width(), frame.uv_height()), (32, 24));
        assert_eq!(frame.y_plane().len(), 64 * 48);
        assert_eq!(frame.u_plane().len(), 32 * 24);
        assert_eq!(frame.v_plane().len(), 32 * 24);
        assert_eq!(frame.field(), FrameField::Progressive);

        frame.y_plane_mut()[0] = 0x80;
        assert_eq!(frame.y_plane()[0], 0x80);
        frame.set_field(FrameField::Interlaced);
        assert_eq!(frame.field(), FrameField::Interlaced);
    }

    #[test]
    fn odd_dimensions_round_chroma_up() {
        let frame = FrameBuffer::new(65, 49);
        assert_eq!((frame.uv_width(), frame.uv_height()), (33, 25));
    }

    #[test]
    fn new_frames_are_black_with_neutral_chroma() {
        let frame = FrameBuffer::new(16, 16);
        assert!(frame.y_plane().iter().all(|&y| y == 0));
        assert!(frame.u_plane().iter().all(|&u| u == 128));
        assert!(frame.v_plane().iter().all(|&v| v == 128));
    }

    #[test]
    fn reset_matches_a_new_frame_without_reallocating() {
        let mut frame = FrameBuffer::new(64, 48);
        let planes = [&frame.y, &frame.u, &frame.v].map(Vec::as_ptr);
        for (width, height) in [(64, 48), (33, 17), (64, 48)] {
            frame.y.fill(1);
            frame.u.fill(2);
            frame.v.fill(3);
            frame.set_field(FrameField::Interlaced);

            frame.reset(width, height);
            let new = FrameBuffer::new(width, height);
            assert_eq!((frame.width(), frame.height()), (width, height));
            assert_eq!(frame.uv_width(), new.uv_width());
            assert_eq!(frame.uv_height(), new.uv_height());
            assert_eq!(frame.field(), FrameField::Progressive);
            assert!(frame.y == new.y && frame.u == new.u && frame.v == new.v);
        }
        assert_eq!([&frame.y, &frame.u, &frame.v].map(Vec::as_ptr), planes);
    }
}
