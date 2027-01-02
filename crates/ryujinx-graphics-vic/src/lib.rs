// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Video Image Compositor (VIC): post-processes decoded video frames -- pixel
//! format conversion, YUV->RGB colour conversion, scaling, and blending -- and
//! writes a displayable surface back to guest memory. Port of C#
//! `Ryujinx.Graphics.Vic`.
//!
//! This is the pure pixel-processing core: the internal [`surface::Surface`]
//! (RGBA16), the [`matrix::ColorMatrix`] colour conversion, and the
//! [`blender::blend_one`] composite. The register file, the guest config-struct
//! parsing, the format reader/writer, and the engine that ties them together are
//! built on top of these.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

pub mod bitfield;
pub mod blender;
mod common;
pub mod config;
pub mod device;
pub mod format;
pub mod matrix;
pub mod reader;
pub mod registers;
pub mod scaler;
pub mod surface;
pub mod writer;

pub use blender::blend_one;
pub use config::{ConfigStruct, DeinterlaceMode, FrameFormat};
pub use device::VicDevice;
pub use format::PixelFormat;
pub use matrix::ColorMatrix;
pub use reader::read_nv12;
pub use registers::{PlaneOffsets, VicRegisters};
pub use surface::{Pixel, Rectangle, Surface};
pub use writer::{PlaneSizes, write_a8b8g8r8, write_a8r8g8b8, write_nv12};
