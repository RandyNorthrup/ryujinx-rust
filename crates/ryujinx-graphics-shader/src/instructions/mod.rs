// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Maxwell/Turing instruction emitters and helpers.
//!
//! Each `inst_emit_*` module translates a category of decoded GPU instructions
//! into the shader IR via [`EmitterContext`](crate::translation::emitter_context::EmitterContext).

pub mod ampere;
pub mod attribute_map;
pub mod inst_emit;
pub mod inst_emit_alu_helper;
pub mod inst_emit_attribute;
pub mod inst_emit_barrier;
pub mod inst_emit_bitfield;
pub mod inst_emit_condition_code;
pub mod inst_emit_conversion;
pub mod inst_emit_float_arithmetic;
pub mod inst_emit_float_comparison;
pub mod inst_emit_float_min_max;
pub mod inst_emit_flow_control;
pub mod inst_emit_helper;
pub mod inst_emit_integer_arithmetic;
pub mod inst_emit_integer_comparison;
pub mod inst_emit_integer_logical;
pub mod inst_emit_integer_min_max;
pub mod inst_emit_memory;
pub mod inst_emit_move;
pub mod inst_emit_multifunction;
pub mod inst_emit_nop;
pub mod inst_emit_predicate;
pub mod inst_emit_shift;
pub mod inst_emit_surface;
pub mod inst_emit_texture;
pub mod inst_emit_video_arithmetic;
pub mod inst_emit_video_min_max;
pub mod inst_emit_warp;
pub mod lop3_expression;
