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
        /// The texture is being resolved for a storage image binding (`IMAGE_LOAD` /
        /// `IMAGE_STORE`), so newly created host textures should request storage usage
        /// up front instead of promoting on first bind.
        const FOR_STORAGE = 1 << 8;
    }
}

#[cfg(test)]
mod tests {
    use super::TextureSearchFlags;

    #[test]
    fn for_storage_flag_is_distinct_and_composable() {
        let storage = TextureSearchFlags::FOR_STORAGE;
        assert_eq!(storage.bits(), 1 << 8);
        assert!(!storage.intersects(TextureSearchFlags::FOR_SAMPLER));
        assert!(!storage.intersects(TextureSearchFlags::FOR_DIRECT_BINDLESS));
        let combined = TextureSearchFlags::FOR_SAMPLER | TextureSearchFlags::FOR_STORAGE;
        assert!(combined.contains(TextureSearchFlags::FOR_SAMPLER));
        assert!(combined.contains(TextureSearchFlags::FOR_STORAGE));
        assert!(!combined.contains(TextureSearchFlags::NO_CREATE));
    }
}
