// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GLSL type reinterpret-cast helpers.

use crate::structured_ir::ast_node::{AstArena, AstNodeData, NodeId, ir_consts};
use crate::translation::aggregate_type::AggregateType;

use super::number_formatter;

/// Reinterpret-casts an AST node expression from `src_type` to `dst_type`.
///
/// For constant operands, attempts direct literal formatting; otherwise
/// wraps the expression string with the appropriate GLSL cast function.
pub fn reinterpret_cast(
    arena: &AstArena,
    expr: &str,
    node: NodeId,
    src_type: AggregateType,
    dst_type: AggregateType,
) -> String {
    reinterpret_cast_expr(expr, node, src_type, dst_type, arena)
}

fn reinterpret_cast_expr(
    expr: &str,
    node: NodeId,
    src_type: AggregateType,
    dst_type: AggregateType,
    arena: &AstArena,
) -> String {
    if src_type == dst_type {
        return expr.to_owned();
    }

    if src_type == AggregateType::FP32 {
        return match dst_type {
            t if t == AggregateType::BOOL => format!("(floatBitsToInt({expr}) != 0)"),
            t if t == AggregateType::S32 => format!("floatBitsToInt({expr})"),
            t if t == AggregateType::U32 => format!("floatBitsToUint({expr})"),
            _ => panic!("Invalid cast from FP32 to {dst_type:?}"),
        };
    }

    if dst_type == AggregateType::FP32 {
        return match src_type {
            t if t == AggregateType::BOOL => {
                let int_expr = reinterpret_bool_to_int(expr, node, AggregateType::S32, arena);
                format!("intBitsToFloat({int_expr})")
            }
            t if t == AggregateType::S32 => format!("intBitsToFloat({expr})"),
            t if t == AggregateType::U32 => format!("uintBitsToFloat({expr})"),
            _ => panic!("Invalid cast from {src_type:?} to FP32"),
        };
    }

    if src_type == AggregateType::BOOL {
        return reinterpret_bool_to_int(expr, node, dst_type, arena);
    }

    if dst_type == AggregateType::BOOL {
        // NOTE: Upstream encloses expr based on precedence; simplified here.
        return format!("({expr} != 0)");
    }

    if dst_type == AggregateType::S32 {
        return format!("int({expr})");
    }

    if dst_type == AggregateType::U32 {
        return format!("uint({expr})");
    }

    panic!("Invalid reinterpret cast from {src_type:?} to {dst_type:?}")
}

fn reinterpret_bool_to_int(
    expr: &str,
    _node: NodeId,
    dst_type: AggregateType,
    _arena: &AstArena,
) -> String {
    let true_expr = number_formatter::format_int_typed(ir_consts::TRUE, dst_type);
    let false_expr = number_formatter::format_int_typed(ir_consts::FALSE, dst_type);

    // NOTE: Upstream encloses expr based on precedence; simplified here.
    format!("({expr} ? {true_expr} : {false_expr})")
}

/// Attempts to format a constant operand directly as `dst_type`.
///
/// Returns `None` if the node is not a constant or if formatting fails.
pub fn try_format_constant(
    arena: &AstArena,
    node: NodeId,
    dst_type: AggregateType,
) -> Option<String> {
    if let AstNodeData::Operand(op) = arena.get(node) {
        if op.op_type == crate::ir::OperandType::Constant {
            return number_formatter::try_format(op.value, dst_type);
        }
    }
    None
}
