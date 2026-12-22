// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GLSL code generator -- entry point.
//!
//! Walks the structured AST and emits GLSL source text.

#![allow(clippy::missing_panics_doc, clippy::only_used_in_recursion)]

use crate::codegen::CodeGenParameters;
use crate::structured_ir::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use crate::structured_ir::structured_function::StructuredFunction;
use crate::structured_ir::structured_program_info::StructuredProgramInfo;
use crate::translation::aggregate_type::AggregateType;

use super::context::CodeGenContext;
use super::declarations;
use super::instructions;
use super::operand_manager;
use super::type_conversion;

/// Generates GLSL source from a structured program.
///
/// # Arguments
/// * `info` - The structured program AST and metadata.
/// * `arena` - The AST node arena.
/// * `parameters` - Code generation parameters.
///
/// # Returns
/// The GLSL source string.
#[must_use]
pub fn generate(
    info: &StructuredProgramInfo,
    arena: &AstArena,
    parameters: &CodeGenParameters<'_>,
) -> String {
    let mut context = CodeGenContext::new(info, parameters);

    declarations::declare(&mut context, info);

    // Forward-declare non-main functions.
    if let Some((main_fn, other_fns)) = info.functions.split_first() {
        for func in other_fns {
            let sig = get_function_signature(&context, func, None);
            context.append_line(&format!("{sig};"));
        }
        context.append_line_empty();

        // Define non-main functions.
        for func in other_fns {
            print_function(&mut context, arena, func, None);
            context.append_line_empty();
        }

        // Main function.
        print_function(&mut context, arena, main_fn, Some("main"));
    }

    context.get_code()
}

fn print_function<'a>(
    context: &mut CodeGenContext<'a>,
    arena: &AstArena,
    function: &'a StructuredFunction,
    func_name: Option<&str>,
) {
    context.current_function = Some(function);

    let sig = get_function_signature(context, function, func_name);
    context.append_line(&sig);
    context.enter_scope();

    declarations::declare_locals(context, function, arena);

    let is_main = func_name == Some("main");
    let uniform_barriers =
        if is_main && !context.host_capabilities.supports_shader_barrier_divergence {
            crate::structured_ir::uniformity::analyze_uniform_barriers_with_functions(
                arena,
                function.main_block,
                &context.info.functions,
            )
        } else {
            std::collections::HashSet::new()
        };
    print_block(
        context,
        arena,
        function.main_block,
        is_main,
        &uniform_barriers,
    );

    context.leave_scope("");
    context.current_function = None;
}

fn get_function_signature(
    context: &CodeGenContext<'_>,
    function: &StructuredFunction,
    func_name: Option<&str>,
) -> String {
    let mut args = Vec::new();

    for (i, &arg_type) in function.in_arguments.iter().enumerate() {
        let type_name = declarations::get_var_type_name(context, arg_type, true);
        let arg_name = operand_manager::argument_name(i);
        args.push(format!("{type_name} {arg_name}"));
    }

    for (i, &arg_type) in function.out_arguments.iter().enumerate() {
        let j = i + function.in_arguments.len();
        let type_name = declarations::get_var_type_name(context, arg_type, true);
        let arg_name = operand_manager::argument_name(j);
        args.push(format!("out {type_name} {arg_name}"));
    }

    let ret_type = declarations::get_var_type_name(context, function.return_type, true);
    let name = func_name.unwrap_or(&function.name);
    let args_str = args.join(", ");

    format!("{ret_type} {name}({args_str})")
}

fn print_block(
    context: &mut CodeGenContext<'_>,
    arena: &AstArena,
    block: NodeId,
    is_main_function: bool,
    uniform_barriers: &std::collections::HashSet<NodeId>,
) {
    let children: Vec<NodeId> = arena.block_children(block);

    for &child in &children {
        match arena.get(child) {
            AstNodeData::Block { block_type, .. } => {
                // Enter block scope.
                match block_type {
                    AstBlockType::DoWhile => {
                        context.append_line("do");
                    }
                    AstBlockType::Else => {
                        context.append_line("else");
                    }
                    AstBlockType::ElseIf => {
                        let cond_expr = get_cond_expr(context, arena, child);
                        context.append_line(&format!("else if ({cond_expr})"));
                    }
                    AstBlockType::If => {
                        let cond_expr = get_cond_expr(context, arena, child);
                        context.append_line(&format!("if ({cond_expr})"));
                    }
                    AstBlockType::While => {
                        let cond_expr = get_cond_expr(context, arena, child);
                        context.append_line(&format!("while ({cond_expr})"));
                    }
                    AstBlockType::Main => {}
                }

                context.enter_scope();
                print_block(context, arena, child, is_main_function, uniform_barriers);
                context.leave_scope("");

                // Do-while condition.
                if *block_type == AstBlockType::DoWhile {
                    let cond_expr = get_cond_expr(context, arena, child);
                    context.append_line(&format!("while ({cond_expr});"));
                }
            }

            AstNodeData::Operation { inst, .. } => {
                if !context.host_capabilities.supports_shader_barrier_divergence
                    && *inst == crate::ir::Instruction::BARRIER
                    && (!is_main_function || !uniform_barriers.contains(&child))
                {
                    // Skip barriers on potentially divergent paths.
                    continue;
                }

                if let Some(expr) = instructions::get_expression(context, arena, child) {
                    context.append_line(&format!("{expr};"));
                }
            }

            AstNodeData::TextureOperation { .. } => {
                if let Some(expr) = instructions::get_expression(context, arena, child) {
                    context.append_line(&format!("{expr};"));
                }
            }

            AstNodeData::Assignment {
                destination,
                source,
            } => {
                let dst = *destination;
                let src = *source;
                let dst_type = instructions::get_node_dest_type(context, arena, dst);
                let src_type = instructions::get_node_dest_type(context, arena, src);

                let dest_expr =
                    instructions::get_expression(context, arena, dst).unwrap_or_default();
                let src_expr = type_conversion::try_format_constant(arena, src, dst_type)
                    .unwrap_or_else(|| {
                        let raw =
                            instructions::get_expression(context, arena, src).unwrap_or_default();
                        type_conversion::reinterpret_cast(arena, &raw, src, src_type, dst_type)
                    });

                context.append_line(&format!("{dest_expr} = {src_expr};"));
            }

            AstNodeData::Comment(text) => {
                context.append_line(&format!("// {text}"));
            }

            AstNodeData::Operand(_) => {
                // Standalone operand nodes shouldn't appear at statement level.
            }
        }
    }
}

fn get_cond_expr(context: &mut CodeGenContext<'_>, arena: &AstArena, block_node: NodeId) -> String {
    arena.block_condition(block_node).map_or_else(
        || "true".to_owned(),
        |cond| {
            let src_type = instructions::get_node_dest_type(context, arena, cond);
            let raw = instructions::get_expression(context, arena, cond)
                .unwrap_or_else(|| "true".to_owned());
            type_conversion::reinterpret_cast(arena, &raw, cond, src_type, AggregateType::BOOL)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::generate;
    use crate::codegen::CodeGenParameters;
    use crate::enums::ShaderStage;
    use crate::structured_ir::ast_node::{AstArena, AstBlockType};
    use crate::structured_ir::shader_properties::ShaderProperties;
    use crate::structured_ir::structured_function::StructuredFunction;
    use crate::structured_ir::structured_program_info::StructuredProgramInfo;
    use crate::translation::aggregate_type::AggregateType;
    use crate::translation::attribute_usage::AttributeUsage;
    use crate::translation::host_capabilities::HostCapabilities;
    use crate::translation::shader_definitions::ShaderDefinitions;
    use crate::translation::target::TargetApi;

    #[test]
    fn compute_shader_emits_wellformed_glsl() {
        let mut arena = AstArena::new();
        let mut info = StructuredProgramInfo::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        info.functions.push(StructuredFunction::new(
            main_block,
            "main".to_string(),
            AggregateType::VOID,
            vec![],
            vec![],
        ));

        let usage = AttributeUsage::new();
        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let host = HostCapabilities::default();
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };

        let glsl = generate(&info, &arena, &params);

        assert!(!glsl.is_empty(), "GLSL output must not be empty");
        assert!(
            glsl.contains("main("),
            "GLSL must declare a main() entry point",
        );
        assert_eq!(
            glsl.matches('{').count(),
            glsl.matches('}').count(),
            "GLSL braces must be balanced",
        );
    }
}
