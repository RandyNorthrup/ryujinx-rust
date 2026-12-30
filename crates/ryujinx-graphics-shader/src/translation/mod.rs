// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader translation pipeline.
//!
//! Translates decoded Maxwell/Turing instructions into an intermediate
//! representation and ultimately into GLSL or SPIR-V output.

pub mod aggregate_type;
pub mod attribute_consts;
pub mod attribute_usage;
pub mod control_flow_graph;
pub mod dominance;
pub mod emitter_context;
pub mod feature_flags;
/// FSI pattern matching for decoded shader functions.
pub mod function_match;
pub mod handle_expr;
pub mod helper_function_manager;
pub mod helper_function_name;
pub mod host_capabilities;
pub mod io_usage;
pub mod mesh_emulation;
pub mod optimizations;
pub mod register_consts;
pub mod register_usage;
pub mod resource_manager;
pub mod resource_reservations;
pub mod shader_definitions;
pub mod shader_header;
pub mod ssa;
pub mod target;
pub mod transform_context;
pub mod transform_feedback_output;
pub mod transform_passes;
pub mod transforms;
pub mod translation_options;
/// Shader translation entry-point and emission pipeline.
pub mod translator;
/// Translation context: full pipeline orchestrator.
pub mod translator_context;
