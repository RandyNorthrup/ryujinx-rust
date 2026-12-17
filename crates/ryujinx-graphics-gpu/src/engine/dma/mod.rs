// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! DMA engine types.

pub mod dma_class;
pub mod dma_class_state;
pub mod dma_class_state_enums;

use crate::engine::types::MemoryLayout;

/// Buffer-to-texture copy parameters for the DMA engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct DmaTexture {
    /// Memory layout of the texture.
    pub memory_layout: MemoryLayout,
    /// Texture width in pixels.
    pub width: i32,
    /// Texture height in pixels.
    pub height: i32,
    /// Texture depth in layers/slices.
    pub depth: i32,
    /// Region Z offset.
    pub region_z: i32,
    /// Region X offset.
    pub region_x: u16,
    /// Region Y offset.
    pub region_y: u16,
}
