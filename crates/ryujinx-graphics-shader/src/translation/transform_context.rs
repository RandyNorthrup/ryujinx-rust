// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Context passed to transform passes during optimization.

use crate::enums::ShaderStage;
use crate::gpu_accessor::GpuAccessor;
use crate::ir::BasicBlock;
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::helper_function_manager::HelperFunctionManager;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::target::{TargetApi, TargetLanguage};

/// Bundles all state needed by transform passes.
pub struct TransformContext<'a> {
    /// Helper function manager for generating built-in functions.
    pub hfm: &'a mut HelperFunctionManager,
    /// Basic blocks being transformed.
    pub blocks: &'a mut Vec<BasicBlock>,
    /// Shader definitions (stage, I/O layout).
    pub definitions: &'a ShaderDefinitions,
    /// Resource manager (buffers, textures, images).
    pub resource_manager: &'a mut ResourceManager,
    /// GPU accessor for querying host capabilities.
    pub gpu_accessor: &'a dyn GpuAccessor,
    /// Target API (OpenGL / Vulkan).
    pub target_api: TargetApi,
    /// Target language (GLSL / SPIRV).
    pub target_language: TargetLanguage,
    /// Shader stage.
    pub stage: ShaderStage,
    /// Accumulated feature flags (mutable reference).
    pub used_features: &'a mut FeatureFlags,
    /// Whether this shader was decoded from Ampere SM86/SM87 ISA (Switch 2).
    pub is_ampere: bool,
}
