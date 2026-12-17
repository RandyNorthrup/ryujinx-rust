// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GLSL code generation context (output buffer + indentation).

#![allow(dead_code)]

use crate::codegen::CodeGenParameters;
use crate::structured_ir::structured_function::StructuredFunction;
use crate::structured_ir::structured_program_info::StructuredProgramInfo;
use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::host_capabilities::HostCapabilities;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::target::TargetApi;

use crate::structured_ir::shader_properties::ShaderProperties;

use super::operand_manager::OperandManager;

/// Indentation string (4 spaces).
const TAB: &str = "    ";

/// GLSL code generation state.
pub struct CodeGenContext<'a> {
    /// The function currently being generated.
    pub current_function: Option<&'a StructuredFunction>,
    /// Program info (functions, IO defs, etc.).
    pub info: &'a StructuredProgramInfo,
    /// Attribute usage for input/output linking.
    pub attribute_usage: &'a AttributeUsage,
    /// Shader pipeline definitions.
    pub definitions: &'a ShaderDefinitions,
    /// Shader resource properties.
    pub properties: &'a ShaderProperties,
    /// Host GPU capabilities.
    pub host_capabilities: &'a HostCapabilities,
    /// Target graphics API.
    pub target_api: TargetApi,
    /// Operand name manager.
    pub operand_manager: OperandManager,

    sb: String,
    level: usize,
    indentation: String,
}

impl<'a> CodeGenContext<'a> {
    /// Creates a new context from program info and codegen parameters.
    pub fn new(info: &'a StructuredProgramInfo, params: &'a CodeGenParameters<'a>) -> Self {
        Self {
            current_function: None,
            info,
            attribute_usage: params.attribute_usage,
            definitions: params.definitions,
            properties: params.properties,
            host_capabilities: params.host_capabilities,
            target_api: params.target_api,
            operand_manager: OperandManager::new(),
            sb: String::new(),
            level: 0,
            indentation: String::new(),
        }
    }

    /// Appends a blank line.
    pub fn append_line_empty(&mut self) {
        self.sb.push('\n');
    }

    /// Appends an indented line.
    pub fn append_line(&mut self, s: &str) {
        self.sb.push_str(&self.indentation);
        self.sb.push_str(s);
        self.sb.push('\n');
    }

    /// Returns the generated GLSL source.
    #[must_use]
    pub fn get_code(self) -> String {
        self.sb
    }

    /// Enters a new scope (appends `{` and increases indent).
    pub fn enter_scope(&mut self) {
        self.append_line("{");
        self.level += 1;
        self.update_indentation();
    }

    /// Leaves the current scope (decreases indent and appends `}` + suffix).
    pub fn leave_scope(&mut self, suffix: &str) {
        if self.level == 0 {
            return;
        }
        self.level -= 1;
        self.update_indentation();
        if suffix.is_empty() {
            self.append_line("}");
        } else {
            self.append_line(&format!("}}{suffix}"));
        }
    }

    /// Returns a function from the program info by index.
    #[must_use]
    pub fn get_function(&self, id: usize) -> &StructuredFunction {
        &self.info.functions[id]
    }

    fn update_indentation(&mut self) {
        self.indentation = TAB.repeat(self.level);
    }
}
