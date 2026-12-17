// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Code generation parameters shared by all backends.

use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::host_capabilities::HostCapabilities;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::target::TargetApi;

use crate::structured_ir::shader_properties::ShaderProperties;

/// Configuration passed into a code generation backend.
pub struct CodeGenParameters<'a> {
    /// Attribute usage information for input/output linking.
    pub attribute_usage: &'a AttributeUsage,
    /// Shader pipeline definitions (stage, topology, etc.).
    pub definitions: &'a ShaderDefinitions,
    /// Shader resource properties (buffers, textures, etc.).
    pub properties: &'a ShaderProperties,
    /// Host GPU capability flags.
    pub host_capabilities: &'a HostCapabilities,
    /// Target graphics API.
    pub target_api: TargetApi,
}
