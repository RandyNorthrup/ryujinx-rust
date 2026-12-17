// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Flags controlling how render targets are updated during draw.

bitflags::bitflags! {
    /// Flags indicating how render targets should be updated.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RenderTargetUpdateFlags: u32 {
        /// No flags.
        const NONE = 0;
        /// Get render target index from control register.
        const USE_CONTROL = 1 << 0;
        /// All render targets are 2D array textures.
        const LAYERED = 1 << 1;
        /// Only a single color target will be used.
        const SINGLE_COLOR = 1 << 2;
        /// Depth-stencil target will be used.
        const UPDATE_DEPTH_STENCIL = 1 << 3;
        /// Data in clip region can be discarded for next use.
        const DISCARD_CLIP = 1 << 4;
        /// Default update flags for draw.
        const UPDATE_ALL = Self::USE_CONTROL.bits() | Self::UPDATE_DEPTH_STENCIL.bits();
    }
}
