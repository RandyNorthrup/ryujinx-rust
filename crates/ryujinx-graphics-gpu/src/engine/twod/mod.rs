// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! 2D engine types.

pub mod twod_class;
pub mod twod_class_state;
pub mod twod_class_state_enums;

pub use twod_class::TwodClass;

use crate::engine::types::{Boolean32, ColorFormat, GpuVa, MemoryLayout};

/// Texture-to-texture (with optional resizing) copy parameters for the 2D engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TwodTexture {
    /// Color format.
    pub format: ColorFormat,
    /// Whether this texture uses a linear (pitch) layout.
    pub linear_layout: Boolean32,
    /// Memory tiling layout.
    pub memory_layout: MemoryLayout,
    /// Texture depth.
    pub depth: i32,
    /// Texture layer.
    pub layer: i32,
    /// Texture stride (pitch).
    pub stride: i32,
    /// Texture width in pixels.
    pub width: i32,
    /// Texture height in pixels.
    pub height: i32,
    /// GPU virtual address.
    pub address: GpuVa,
}
