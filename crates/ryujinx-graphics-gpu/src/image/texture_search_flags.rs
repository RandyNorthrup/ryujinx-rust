// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

bitflags::bitflags! {
    /// Texture search flags -- comparison rules for texture lookup.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct TextureSearchFlags: u32 {
        /// No flags.
        const NONE = 0;
        /// Searching for a sampler texture.
        const FOR_SAMPLER = 1 << 1;
        /// Searching for a copy source/destination.
        const FOR_COPY = 1 << 2;
        /// Allow depth/stencil aliasing.
        const DEPTH_ALIAS = 1 << 3;
        /// Apply resolution upscale.
        const WITH_UPSCALE = 1 << 4;
        /// Do not create the texture if missing.
        const NO_CREATE = 1 << 5;
        /// Discard existing data.
        const DISCARD_DATA = 1 << 6;
        /// The texture is for a direct-from-pool bindless table.
        const FOR_DIRECT_BINDLESS = 1 << 7;
    }
}
