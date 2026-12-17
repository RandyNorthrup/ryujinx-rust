// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! VP8 codec types. Port of C# `Ryujinx.Graphics.Video` `Vp8PictureInfo`.
//!
//! NVDEC delivers VP8 frames without their uncompressed frame header; the
//! decoder reconstructs it from a [`Vp8PictureInfo`] (the few fields the header
//! needs) and prepends it to the compressed data.

use crate::decoder::Decoder;
use crate::surface::FrameBuffer;

/// The VP8 picture parameters NVDEC passes to the decoder. Port of C#
/// `Vp8PictureInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Vp8PictureInfo {
    /// Whether this is a key frame (vs. an inter frame).
    pub key_frame: bool,
    /// Size of the first partition (frame + macroblock header partition).
    pub first_part_size: u32,
    /// The VP8 bitstream version (0..=3).
    pub version: u32,
    /// Frame width in pixels.
    pub frame_width: u16,
    /// Frame height in pixels.
    pub frame_height: u16,
}

/// A VP8 decoder.
pub trait Vp8Decoder: Decoder {
    /// Decodes one VP8 frame (`picture_info` + the header-less `bitstream`) into
    /// `output`. Returns whether decoding succeeded.
    fn decode(
        &mut self,
        picture_info: &Vp8PictureInfo,
        output: &mut FrameBuffer,
        bitstream: &[u8],
    ) -> bool;
}
