// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture format conversion, block-linear layout swizzling, and size calculation
//! for Nintendo Switch GPU textures.
//!
//! Corresponds to C# `Ryujinx.Graphics.Texture`.

#![deny(warnings)]
#![deny(clippy::all)]
// Pedantic/nursery relaxed for dense bit-manipulation code.
#![allow(clippy::pedantic)]
#![allow(clippy::nursery)]

pub mod block_linear_constants;
pub mod block_linear_layout;
pub mod bpp12_pixel;
pub mod decoders;
pub mod encoders;
pub mod layout_converter;
pub mod offset_calculator;
pub mod pixel_converter;
pub mod region;
pub mod size;
pub mod size_calculator;
pub mod size_info;
pub mod utils;
pub(crate) mod worker_pool;

pub use block_linear_constants::{GOB_HEIGHT, GOB_SIZE, GOB_STRIDE};
pub use block_linear_layout::BlockLinearLayout;
pub use bpp12_pixel::Bpp12Pixel;
pub use layout_converter::HOST_STRIDE_ALIGNMENT;
pub use offset_calculator::OffsetCalculator;
pub use region::Region;
pub use size::Size;
pub use size_info::SizeInfo;

#[cfg(test)]
mod tests {
    #[test]
    fn crate_loads() {
        // Verifies the crate compiles and links.
    }
}
