// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NVDEC video decoding: the FFmpeg-backed codec decoders (H.264, ...) that
//! turn NVDEC slice bitstreams into YUV surfaces. Port of C#
//! `Ryujinx.Graphics.Nvdec` + `Ryujinx.Graphics.Nvdec.FFmpeg`.
//!
//! This crate may contain unsafe code in specific modules where FFI
//! or low-level operations require it. All unsafe blocks must include
//! a SAFETY comment explaining the invariants.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// Note: unsafe_code is allowed in this crate for FFI / low-level ops.
// Individual modules should use #![deny(unsafe_code)] where possible.

pub mod application_id;
mod bitstream_writer;
pub mod device;
pub mod ffmpeg_decoder;
pub mod h264;
pub mod memory;
pub mod picture_info;
pub mod sps_pps;
pub mod stream_decoder;
pub mod surface_writer;
pub mod vp8;
pub mod vp8_picture_info;
pub mod vp9;
pub mod vp9_picture_info;

pub use application_id::ApplicationId;
pub use device::{NvdecDevice, NvdecRegisters};
pub use ffmpeg_decoder::{FfmpegDecoder, FfmpegError};
pub use h264::FfmpegH264Decoder;
pub use memory::DeviceMemory;
pub use picture_info::PictureInfo;
pub use stream_decoder::{Nv12Frame, StreamCodec, StreamDecoder, nv12_layout};
pub use vp8::FfmpegVp8Decoder;
pub use vp9::FfmpegVp9Decoder;
pub use vp9_picture_info::Vp9PictureSetup;
