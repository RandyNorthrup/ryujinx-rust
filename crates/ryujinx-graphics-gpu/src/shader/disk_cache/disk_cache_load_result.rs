// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader disk cache load result codes.

/// Result of a shader cache load operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiskCacheLoadResult {
    /// No error.
    Success,
    /// File cannot be accessed.
    NoAccess,
    /// Constant buffer 1 data length is too low for shader translation.
    InvalidCb1DataLength,
    /// Cache is missing a texture array length used by the shader.
    MissingTextureArrayLength,
    /// Cache is missing a texture descriptor used by the shader.
    MissingTextureDescriptor,
    /// File is corrupted (generic).
    FileCorruptedGeneric,
    /// File is corrupted (invalid magic value).
    FileCorruptedInvalidMagic,
    /// File is corrupted (invalid length).
    FileCorruptedInvalidLength,
    /// File is incompatible with the current emulator version.
    IncompatibleVersion,
}

impl DiskCacheLoadResult {
    /// Returns a human-readable error message for this result.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::Success => "No error.",
            Self::NoAccess => "Could not access the cache file.",
            Self::InvalidCb1DataLength => "Constant buffer 1 data length is too low.",
            Self::MissingTextureArrayLength => "Texture array length missing from the cache file.",
            Self::MissingTextureDescriptor => "Texture descriptor missing from the cache file.",
            Self::FileCorruptedGeneric => "The cache file is corrupted.",
            Self::FileCorruptedInvalidMagic => "Magic check failed, the cache file is corrupted.",
            Self::FileCorruptedInvalidLength => "Length check failed, the cache file is corrupted.",
            Self::IncompatibleVersion => {
                "The version of the disk cache is not compatible with this version of the emulator."
            }
        }
    }
}
