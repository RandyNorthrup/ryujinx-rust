// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Codec-independent video-decode types: the decoder/surface traits and the
//! per-codec picture-info structs shared by NVDEC and the software codecs. Port
//! of C# `Ryujinx.Graphics.Video`.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

pub mod decoder;
pub mod h264;
pub mod surface;
pub mod vp8;

pub use decoder::Decoder;
pub use h264::{H264Decoder, H264Flags, H264PictureInfo};
pub use surface::{FrameBuffer, FrameField, Surface};
pub use vp8::{Vp8Decoder, Vp8PictureInfo};
