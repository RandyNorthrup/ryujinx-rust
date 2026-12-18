// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sampler and image declaration types for the SPIR-V backend.

use spv_generator::Word;

/// A declared sampler variable with its associated SPIR-V types.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct SamplerDeclaration {
    /// The `OpTypeImage` ID.
    pub image_type: Word,
    /// The `OpTypeSampledImage` ID.
    pub sampled_image_type: Word,
    /// The pointer type for the sampled image.
    pub sampled_image_pointer_type: Word,
    /// The variable ID.
    pub image: Word,
    /// Whether this is an indexed (array) sampler.
    pub is_indexed: bool,
    /// Whether the underlying `UniformConstant` variable has pointee `image_type`
    /// (separate texture, standalone sampler, or `DimBuffer` texel buffer) rather
    /// than `OpTypeSampledImage`.
    pub is_plain_image: bool,
}

/// A declared image variable with its associated SPIR-V types.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct ImageDeclaration {
    /// The `OpTypeImage` ID.
    pub image_type: Word,
    /// The pointer type for the image.
    pub image_pointer_type: Word,
    /// The variable ID.
    pub image: Word,
    /// Whether this is an indexed (array) image.
    pub is_indexed: bool,
}
