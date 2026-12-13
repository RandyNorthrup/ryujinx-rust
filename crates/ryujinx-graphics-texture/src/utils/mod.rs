// SPDX-License-Identifier: MIT
//! Utility types and tables for BC6/BC7 texture block decoding and encoding.
//!
//! Ported from C# `Ryujinx.Graphics.Texture.Utils`.

pub mod bc67_tables;
pub mod bc67_utils;
pub mod bc7_mode_info;
pub mod block;
pub mod rgba_color32;
pub mod rgba_color8;

pub use bc7_mode_info::BC7ModeInfo;
pub use bc67_tables::*;
pub use bc67_utils::*;
pub use block::Block;
pub use rgba_color8::RgbaColor8;
pub use rgba_color32::RgbaColor32;
