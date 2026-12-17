// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Structured intermediate representation for shader code generation.
//!
//! Converts the low-level SSA IR into a high-level AST suitable for
//! emitting GLSL or SPIR-V.  Includes goto elimination ("Taming Control
//! Flow"), expression propagation, and phi-function removal.

pub mod ast_block_visitor;
pub mod ast_node;
pub mod ast_optimizer;
pub mod definitions;
pub mod goto_elimination;
pub mod goto_statement;
pub mod helper_functions_mask;
pub mod instruction_info;
pub mod operand_info;
pub mod phi_functions;
pub mod shader_properties;
pub mod structured_function;
pub mod structured_program;
pub mod structured_program_context;
pub mod structured_program_info;
pub mod uniformity;

pub use ast_node::{
    AstArena, AstBlockType, AstNodeData, AstOperandData, AstTextureOperationData, NodeId,
};
pub use definitions::{
    BufferDefinition, BufferLayout, IoDefinition, MemoryDefinition, StructureField, StructureType,
    TextureDefinition,
};
pub use goto_statement::GotoStatement;
pub use helper_functions_mask::HelperFunctionsMask;
pub use instruction_info::InstructionInfo;
pub use operand_info::OperandInfo;
pub use shader_properties::ShaderProperties;
pub use structured_function::StructuredFunction;
pub use structured_program_info::StructuredProgramInfo;
