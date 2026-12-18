// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SPIR-V generator driver.
//!
//! Orchestrates: capabilities -> declarations -> function generation ->
//! execution modes -> binary output.

#![allow(clippy::too_many_lines)]
#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use crate::enums::{InputTopology, OutputTopology, ShaderStage, TessPatchType, TessSpacing};
use crate::ir::{Instruction, IoVariable, OperandType, StorageKind};
use crate::structured_ir::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use crate::structured_ir::definitions::IoDefinition;
use crate::structured_ir::helper_functions_mask::HelperFunctionsMask;
use crate::structured_ir::structured_program_info::StructuredProgramInfo;
use crate::translation::aggregate_type::AggregateType;
use crate::translation::target::TargetApi;

use super::context::CodeGenContext;
use super::declarations;
use super::enum_conversion;

use spv_generator::spirv;

use crate::codegen::parameters::CodeGenParameters;

const NEEDS_INVOCATION_ID_MASK: HelperFunctionsMask = HelperFunctionsMask::SWIZZLE_ADD;

/// Generate a SPIR-V binary from a structured program.
///
/// Returns the binary as a `Vec<u8>`.
///
/// # Panics
///
/// Panics if any SPIR-V module operation fails (e.g. `begin_function`, `begin_block`).
pub fn generate(
    info: &mut StructuredProgramInfo,
    arena: &AstArena,
    parameters: &CodeGenParameters<'_>,
) -> Vec<u8> {
    // Pre-mutate info before borrowing into context.
    if info
        .helper_functions_mask
        .intersects(NEEDS_INVOCATION_ID_MASK)
    {
        info.io_definitions.insert(IoDefinition::simple(
            StorageKind::Input,
            IoVariable::SubgroupLaneId,
        ));
    }

    let mut context = CodeGenContext::new(info, arena, parameters);

    // -- Capabilities -----------------------------------------------------

    context.module.add_capability(spirv::Capability::Shader);
    context
        .module
        .set_memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);

    context
        .module
        .add_capability(spirv::Capability::GroupNonUniformBallot);
    context
        .module
        .add_capability(spirv::Capability::GroupNonUniformShuffle);
    context
        .module
        .add_capability(spirv::Capability::GroupNonUniformVote);
    context
        .module
        .add_capability(spirv::Capability::ImageBuffer);
    context
        .module
        .add_capability(spirv::Capability::ImageGatherExtended);
    context.module.add_capability(spirv::Capability::ImageQuery);
    context
        .module
        .add_capability(spirv::Capability::SampledBuffer);

    // Emit dynamic texture/image capabilities matching actual shader declarations.
    let mut needs_runtime_array = false;
    let mut needs_sampled_1d = false;
    let mut needs_sampled_cube_array = false;
    let mut needs_uniform_tb_non_uniform = false;
    for tex in context.properties.textures().values() {
        let base = tex.sampler_type.base_type();
        if base == crate::enums::SamplerType::TEXTURE_1D.bits() {
            needs_sampled_1d = true;
        }
        if base == crate::enums::SamplerType::TEXTURE_CUBE.bits() && tex.sampler_type.is_array() {
            needs_sampled_cube_array = true;
        }
        if tex.array_length == 0 {
            needs_runtime_array = true;
        }
        if base == crate::enums::SamplerType::TEXTURE_BUFFER.bits() && tex.array_length != 1 {
            needs_uniform_tb_non_uniform = true;
        }
    }
    let mut needs_image_1d = false;
    let mut needs_image_cube_array = false;
    let mut needs_storage_ms = false;
    let mut needs_storage_unformatted = false;
    let mut needs_storage_extended = false;
    let mut needs_storage_tb_non_uniform = false;
    for img in context.properties.images().values() {
        let base = img.sampler_type.base_type();
        if base == crate::enums::SamplerType::TEXTURE_1D.bits() {
            needs_image_1d = true;
        }
        if base == crate::enums::SamplerType::TEXTURE_CUBE.bits() && img.sampler_type.is_array() {
            needs_image_cube_array = true;
        }
        if img.sampler_type.is_multisample() {
            needs_storage_ms = true;
        }
        if img.format == crate::enums::TextureFormat::Unknown {
            needs_storage_unformatted = true;
        } else if !matches!(
            img.format,
            crate::enums::TextureFormat::R32Float
                | crate::enums::TextureFormat::R32Sint
                | crate::enums::TextureFormat::R32Uint
                | crate::enums::TextureFormat::R8G8B8A8Unorm
                | crate::enums::TextureFormat::R8G8B8A8Snorm
                | crate::enums::TextureFormat::R8G8B8A8Sint
                | crate::enums::TextureFormat::R8G8B8A8Uint
                | crate::enums::TextureFormat::R16G16B16A16Float
                | crate::enums::TextureFormat::R16G16B16A16Sint
                | crate::enums::TextureFormat::R16G16B16A16Uint
                | crate::enums::TextureFormat::R32G32B32A32Float
                | crate::enums::TextureFormat::R32G32B32A32Sint
                | crate::enums::TextureFormat::R32G32B32A32Uint
        ) {
            needs_storage_extended = true;
        }
        if img.array_length == 0 {
            needs_runtime_array = true;
        }
        if base == crate::enums::SamplerType::TEXTURE_BUFFER.bits() && img.array_length != 1 {
            needs_storage_tb_non_uniform = true;
        }
    }
    if needs_sampled_1d {
        context.module.add_capability(spirv::Capability::Sampled1D);
    }
    if needs_image_1d {
        context.module.add_capability(spirv::Capability::Image1D);
    }
    if needs_sampled_cube_array {
        context
            .module
            .add_capability(spirv::Capability::SampledCubeArray);
    }
    if needs_image_cube_array {
        context
            .module
            .add_capability(spirv::Capability::ImageCubeArray);
    }
    if needs_storage_ms {
        context
            .module
            .add_capability(spirv::Capability::StorageImageMultisample);
    }
    if needs_storage_unformatted {
        context
            .module
            .add_capability(spirv::Capability::StorageImageReadWithoutFormat);
        context
            .module
            .add_capability(spirv::Capability::StorageImageWriteWithoutFormat);
    }
    if needs_storage_extended {
        context
            .module
            .add_capability(spirv::Capability::StorageImageExtendedFormats);
    }
    if needs_runtime_array {
        context.module.add_extension("SPV_EXT_descriptor_indexing");
        context
            .module
            .add_capability(spirv::Capability::RuntimeDescriptorArray);
    }
    if context
        .host_capabilities
        .supports_shader_non_uniform_indexing
        && (needs_uniform_tb_non_uniform || needs_storage_tb_non_uniform)
    {
        context.module.add_extension("SPV_EXT_descriptor_indexing");
        context
            .module
            .add_capability(spirv::Capability::ShaderNonUniform);
        if needs_uniform_tb_non_uniform {
            context
                .module
                .add_capability(spirv::Capability::UniformTexelBufferArrayNonUniformIndexing);
        }
        if needs_storage_tb_non_uniform {
            context
                .module
                .add_capability(spirv::Capability::StorageTexelBufferArrayNonUniformIndexing);
        }
    }

    if context.host_capabilities.supports_shader_float64 {
        context.module.add_capability(spirv::Capability::Float64);
    }

    if context.definitions.transform_feedback_enabled && context.definitions.last_in_vertex_pipeline
    {
        context
            .module
            .add_capability(spirv::Capability::TransformFeedback);
    }

    // Stage-specific capabilities
    match context.definitions.stage {
        ShaderStage::Fragment => {
            if context
                .info
                .io_definitions
                .contains(&IoDefinition::simple(StorageKind::Input, IoVariable::Layer))
                || context.info.io_definitions.contains(&IoDefinition::simple(
                    StorageKind::Input,
                    IoVariable::PrimitiveId,
                ))
            {
                context.module.add_capability(spirv::Capability::Geometry);
            }
            if context.info.io_definitions.contains(&IoDefinition::simple(
                StorageKind::Input,
                IoVariable::SampleId,
            )) {
                context
                    .module
                    .add_capability(spirv::Capability::SampleRateShading);
            }
            if context.host_capabilities.supports_fragment_shader_interlock {
                context
                    .module
                    .add_capability(spirv::Capability::FragmentShaderPixelInterlockEXT);
                context
                    .module
                    .add_extension("SPV_EXT_fragment_shader_interlock");
            }
        }
        ShaderStage::Geometry => {
            context.module.add_capability(spirv::Capability::Geometry);
            context
                .module
                .add_capability(spirv::Capability::ClipDistance);
            context
                .module
                .add_capability(spirv::Capability::CullDistance);
            context
                .module
                .add_capability(spirv::Capability::GeometryPointSize);
            if context.info.io_definitions.contains(&IoDefinition::simple(
                StorageKind::Output,
                IoVariable::ViewportIndex,
            )) {
                context
                    .module
                    .add_capability(spirv::Capability::MultiViewport);
            }
            if context.definitions.gp_passthrough
                && context
                    .host_capabilities
                    .supports_geometry_shader_passthrough
            {
                context
                    .module
                    .add_extension("SPV_NV_geometry_shader_passthrough");
                context
                    .module
                    .add_capability(spirv::Capability::GeometryShaderPassthroughNV);
            }
        }
        ShaderStage::TessellationControl | ShaderStage::TessellationEvaluation => {
            context
                .module
                .add_capability(spirv::Capability::Tessellation);
            context
                .module
                .add_capability(spirv::Capability::ClipDistance);
            context
                .module
                .add_capability(spirv::Capability::CullDistance);
            context
                .module
                .add_capability(spirv::Capability::TessellationPointSize);
        }
        ShaderStage::Vertex => {
            context
                .module
                .add_capability(spirv::Capability::ClipDistance);
            context
                .module
                .add_capability(spirv::Capability::CullDistance);
            context
                .module
                .add_capability(spirv::Capability::DrawParameters);
        }
        ShaderStage::Compute => {}
    }

    // Viewport index layer extension
    if !matches!(
        context.definitions.stage,
        ShaderStage::Fragment | ShaderStage::Geometry | ShaderStage::Compute
    ) && (context.info.io_definitions.contains(&IoDefinition::simple(
        StorageKind::Output,
        IoVariable::Layer,
    )) || context.info.io_definitions.contains(&IoDefinition::simple(
        StorageKind::Output,
        IoVariable::ViewportIndex,
    ))) {
        context
            .module
            .add_extension("SPV_EXT_shader_viewport_index_layer");
        context
            .module
            .add_capability(spirv::Capability::ShaderViewportIndexLayerEXT);
    }

    if context.info.io_definitions.contains(&IoDefinition::simple(
        StorageKind::Output,
        IoVariable::ViewportMask,
    )) {
        context.module.add_extension("SPV_NV_viewport_array2");
        context
            .module
            .add_capability(spirv::Capability::ShaderViewportMaskNV);
    }

    // -- Declarations -----------------------------------------------------

    declarations::declare_all(&mut context);

    // -- Function declarations --------------------------------------------

    // Pre-allocate every function's id so calls can reference functions that
    // are generated later; the bodies are emitted in the second pass (each
    // `OpFunction` must be defined exactly once for the module to validate).
    let num_functions = context.info.functions.len();
    for func_index in 0..num_functions {
        let function = context.info.functions[func_index].clone();
        let spv_func = context.module.id();
        context.declare_function(func_index, function, spv_func);
    }

    // -- Function generation ----------------------------------------------

    for func_index in 0..num_functions {
        generate_function(&mut context, func_index);
    }

    // -- Output -----------------------------------------------------------

    context.module.generate()
}

fn generate_function(context: &mut CodeGenContext<'_>, func_index: usize) {
    let (function, spv_func) = context.get_function(func_index).clone();

    context.current_function = Some(function.clone());
    // Re-open the function for body generation.
    // NOTE: In rspirv, we need a different approach - we generate inline.
    // For now, we generate the function body. The function was already declared.
    context.start_function(func_index == 0);
    if func_index == 0 && !context.host_capabilities.supports_shader_barrier_divergence {
        context.uniform_barriers = crate::structured_ir::uniformity::analyze_uniform_barriers(
            context.arena,
            function.main_block,
        );
    } else {
        context.uniform_barriers.clear();
    }

    // Rebuild function (rspirv requires sequential build)
    let ret_type = context.get_type(function.return_type, 1);
    let total_args = function.in_arguments.len() + function.out_arguments.len();
    let mut func_arg_types = Vec::new();
    for arg_index in 0..total_args {
        let arg_type = function.get_argument_type(arg_index);
        let spv_type = context.get_type(arg_type, 1);
        let ptr_type = context
            .module
            .type_pointer(None, spirv::StorageClass::Function, spv_type);
        func_arg_types.push(ptr_type);
    }
    let func_type = context.module.type_function(ret_type, &func_arg_types);
    let _func_id = context
        .module
        .begin_function(
            ret_type,
            Some(spv_func),
            spirv::FunctionControl::NONE,
            func_type,
        )
        .expect("begin function");

    declarations::declare_parameters(context, &function);

    context.enter_block(function.main_block);

    declarations::declare_locals(context, &function);

    generate_block(context, function.main_block);

    // Ensure function ends with a return
    let children = context.arena.block_children(function.main_block);
    let needs_return = if let Some(&last) = children.last() {
        if let AstNodeData::Operation { inst, .. } = context.arena.get(last) {
            let op = inst.opcode();
            op != Instruction::RETURN.bits() && op != Instruction::DISCARD.bits()
        } else {
            true
        }
    } else {
        true
    };

    if needs_return {
        context.module.ret().expect("return");
    }

    context.module.end_function().expect("end function");

    // -- Entry point and execution modes (main function only) -------------

    if func_index == 0 {
        let exec_model = enum_conversion::convert_stage(context.definitions.stage);
        let interface = context.get_main_interface();
        context
            .module
            .add_entry_point(exec_model, spv_func, "main", &interface);

        add_execution_modes(context, spv_func);
    }
}

fn add_execution_modes(context: &mut CodeGenContext<'_>, spv_func: spv_generator::Word) {
    match context.definitions.stage {
        ShaderStage::TessellationControl => {
            context.module.add_execution_mode_with(
                spv_func,
                spirv::ExecutionMode::OutputVertices,
                [context.definitions.threads_per_input_primitive as u32],
            );
        }
        ShaderStage::TessellationEvaluation => {
            match context.definitions.tess_patch_type() {
                TessPatchType::Isolines => {
                    context
                        .module
                        .add_execution_mode(spv_func, spirv::ExecutionMode::Isolines);
                }
                TessPatchType::Triangles => {
                    context
                        .module
                        .add_execution_mode(spv_func, spirv::ExecutionMode::Triangles);
                }
                TessPatchType::Quads => {
                    context
                        .module
                        .add_execution_mode(spv_func, spirv::ExecutionMode::Quads);
                }
            }

            match context.definitions.tess_spacing() {
                TessSpacing::EqualSpacing => {
                    context
                        .module
                        .add_execution_mode(spv_func, spirv::ExecutionMode::SpacingEqual);
                }
                TessSpacing::FractionalEvenSpacing => {
                    context
                        .module
                        .add_execution_mode(spv_func, spirv::ExecutionMode::SpacingFractionalEven);
                }
                TessSpacing::FractionalOddSpacing => {
                    context
                        .module
                        .add_execution_mode(spv_func, spirv::ExecutionMode::SpacingFractionalOdd);
                }
            }

            let mut tess_cw = context.definitions.tess_cw();
            if context.target_api == TargetApi::Vulkan {
                tess_cw = !tess_cw;
            }

            if tess_cw {
                context
                    .module
                    .add_execution_mode(spv_func, spirv::ExecutionMode::VertexOrderCw);
            } else {
                context
                    .module
                    .add_execution_mode(spv_func, spirv::ExecutionMode::VertexOrderCcw);
            }
        }
        ShaderStage::Geometry => {
            let input_mode = match context.definitions.input_topology() {
                InputTopology::Points => spirv::ExecutionMode::InputPoints,
                InputTopology::Lines => spirv::ExecutionMode::InputLines,
                InputTopology::LinesAdjacency => spirv::ExecutionMode::InputLinesAdjacency,
                InputTopology::Triangles => spirv::ExecutionMode::Triangles,
                InputTopology::TrianglesAdjacency => spirv::ExecutionMode::InputTrianglesAdjacency,
            };
            context.module.add_execution_mode(spv_func, input_mode);

            context.module.add_execution_mode_with(
                spv_func,
                spirv::ExecutionMode::Invocations,
                [context.definitions.threads_per_input_primitive as u32],
            );

            let output_mode = match context.definitions.output_topology {
                OutputTopology::PointList => spirv::ExecutionMode::OutputPoints,
                OutputTopology::LineStrip => spirv::ExecutionMode::OutputLineStrip,
                OutputTopology::TriangleStrip => spirv::ExecutionMode::OutputTriangleStrip,
            };
            context.module.add_execution_mode(spv_func, output_mode);

            context.module.add_execution_mode_with(
                spv_func,
                spirv::ExecutionMode::OutputVertices,
                [context.definitions.max_output_vertices as u32],
            );
        }
        ShaderStage::Fragment => {
            // Vulkan SPIR-V forbids `OriginLowerLeft` (`VUID-StandaloneSpirv-OriginLowerLeft-04653`).
            if context.target_api == crate::translation::target::TargetApi::Vulkan
                || context.definitions.origin_upper_left()
            {
                context
                    .module
                    .add_execution_mode(spv_func, spirv::ExecutionMode::OriginUpperLeft);
            } else {
                context
                    .module
                    .add_execution_mode(spv_func, spirv::ExecutionMode::OriginLowerLeft);
            }

            if context.info.io_definitions.contains(&IoDefinition::simple(
                StorageKind::Output,
                IoVariable::FragmentOutputDepth,
            )) {
                context
                    .module
                    .add_execution_mode(spv_func, spirv::ExecutionMode::DepthReplacing);
            }

            if context.definitions.early_z_force() {
                context
                    .module
                    .add_execution_mode(spv_func, spirv::ExecutionMode::EarlyFragmentTests);
            }

            if context
                .info
                .helper_functions_mask
                .contains(HelperFunctionsMask::FSI)
                && context.host_capabilities.supports_fragment_shader_interlock
            {
                context
                    .module
                    .add_execution_mode(spv_func, spirv::ExecutionMode::PixelInterlockOrderedEXT);
            }
        }
        ShaderStage::Compute => {
            context.module.add_execution_mode_with(
                spv_func,
                spirv::ExecutionMode::LocalSize,
                [
                    context.definitions.compute_local_size_x as u32,
                    context.definitions.compute_local_size_y as u32,
                    context.definitions.compute_local_size_z as u32,
                ],
            );
        }
        ShaderStage::Vertex => {}
    }

    if context.definitions.transform_feedback_enabled && context.definitions.last_in_vertex_pipeline
    {
        context
            .module
            .add_execution_mode(spv_func, spirv::ExecutionMode::Xfb);
    }
}

fn generate_block(context: &mut CodeGenContext<'_>, block: NodeId) {
    let children = context.arena.block_children(block);
    for child in children {
        let data = context.arena.get(child).clone();
        match &data {
            AstNodeData::Assignment {
                destination,
                source,
            } => {
                let dest_id = *destination;
                let src_id = *source;
                let dest_data = context.arena.operand(dest_id);
                let var_type = dest_data.var_type;
                let op_type = dest_data.op_type;
                match op_type {
                    OperandType::LocalVariable => {
                        let src = context.get(var_type, src_id);
                        let ptr = context.get_local_pointer(dest_id);
                        context.module.store(ptr, src, None).expect("store");
                    }
                    OperandType::Argument => {
                        let src = context.get(var_type, src_id);
                        let ptr = context.get_argument_pointer(dest_data.value as usize);
                        context.module.store(ptr, src, None).expect("store");
                    }
                    _ => panic!("unexpected assignment dest type {op_type:?}"),
                }
            }
            AstNodeData::Operation { .. } | AstNodeData::TextureOperation { .. } => {
                super::instructions::generate(context, child);
            }
            AstNodeData::Operand(_) | AstNodeData::Comment(_) => {
                // Operand/comment nodes need no codegen.
            }
            AstNodeData::Block { .. } => {
                // Nested block - handle if/dowhile/else
                let block_type = context.arena.block_type(child);
                match block_type {
                    AstBlockType::If => {
                        generate_if_block(context, child, block);
                    }
                    AstBlockType::DoWhile => {
                        generate_do_while_block(context, child, block);
                    }
                    AstBlockType::Else | AstBlockType::ElseIf => {
                        // Handled as part of the if block
                        context.enter_block(child);
                        generate_block(context, child);
                        finish_child_block(context, child, block);
                    }
                    AstBlockType::Main => {
                        generate_block(context, child);
                    }
                    AstBlockType::While => {
                        // While loops use the same pattern as do-while.
                        generate_do_while_block(context, child, block);
                    }
                }
            }
        }
    }
}

fn generate_if_block(context: &mut CodeGenContext<'_>, if_block: NodeId, merge_block: NodeId) {
    let condition_node = context
        .arena
        .block_condition(if_block)
        .expect("if condition");
    let condition = context.get(AggregateType::BOOL, condition_node);

    // Check for else block
    let siblings = context.arena.block_children(merge_block);
    let mut else_block = None;
    let mut found_self = false;
    for &sib in &siblings {
        if sib == if_block {
            found_self = true;
            continue;
        }
        if found_self && context.arena.is_block(sib) {
            let bt = context.arena.block_type(sib);
            if matches!(bt, AstBlockType::Else | AstBlockType::ElseIf) {
                else_block = Some(sib);
            }
            break;
        }
        if found_self {
            break;
        }
    }

    let merge_label = context.get_next_label(merge_block);
    let true_label = context.get_next_label(if_block);
    let false_label = else_block.map_or(merge_label, |eb| context.get_next_label(eb));

    context
        .module
        .selection_merge(merge_label, spirv::SelectionControl::NONE)
        .expect("selection merge");
    context
        .module
        .branch_conditional(condition, true_label, false_label, [])
        .expect("branch conditional");

    context.enter_block(if_block);
    generate_block(context, if_block);
    finish_child_block(context, if_block, merge_block);
}

fn generate_do_while_block(
    context: &mut CodeGenContext<'_>,
    loop_block: NodeId,
    merge_block: NodeId,
) {
    let continue_target = context.module.id();

    let loop_header = context.new_block();
    context
        .loop_targets
        .insert(loop_block, (loop_header, continue_target));

    let merge_label = context.get_next_label(merge_block);
    context
        .module
        .loop_merge(merge_label, continue_target, spirv::LoopControl::NONE)
        .expect("loop merge");

    let first_label = context.get_first_label(loop_block);
    context.module.branch(first_label).expect("branch");

    context.enter_block(loop_block);
    generate_block(context, loop_block);

    // Branch to continue target unless the loop body already ended with a
    // control-flow terminator (`break`, `continue`, `return`, `discard`).
    if !context.is_last_cf(loop_block) {
        context.module.branch(continue_target).expect("branch");
    }
    context
        .module
        .begin_block(Some(continue_target))
        .expect("begin block");

    if let Some(cond_node) = context.arena.block_condition(loop_block) {
        let condition = context.get(AggregateType::BOOL, cond_node);
        let merge_label_2 = context.get_next_label(merge_block);
        context
            .module
            .branch_conditional(condition, loop_header, merge_label_2, [])
            .expect("branch conditional");
    } else {
        let merge_label_2 = context.get_next_label(merge_block);
        context.module.branch(merge_label_2).expect("branch");
    }

    // Re-enter the parent merge block (mirrors C# `BlockLeft` after DoWhile).
    finish_child_block(context, loop_block, merge_block);
}

fn finish_child_block(context: &mut CodeGenContext<'_>, child: NodeId, parent: NodeId) {
    let is_loop = matches!(
        context.arena.block_type(child),
        AstBlockType::DoWhile | AstBlockType::While
    );

    if !is_loop {
        let last_is_cf = context.is_last_cf(child);
        if !last_is_cf {
            let next_label = context.get_next_label(parent);
            context.module.branch(next_label).expect("branch");
        }
    }

    let has_else = context.has_else_sibling(child);
    if !has_else {
        context.enter_block(parent);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured_ir::shader_properties::ShaderProperties;
    use crate::translation::attribute_usage::AttributeUsage;
    use crate::translation::host_capabilities::HostCapabilities;
    use crate::translation::shader_definitions::ShaderDefinitions;

    /// Compiles a minimal (empty `main`) shader for the given definitions to
    /// SPIR-V, exercising the full SPIR-V backend.
    fn gen_spirv(defs: &ShaderDefinitions) -> Vec<u8> {
        let mut arena = AstArena::new();
        let mut info = StructuredProgramInfo::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        info.functions.push(
            crate::structured_ir::structured_function::StructuredFunction::new(
                main_block,
                "main".to_string(),
                AggregateType::VOID,
                vec![],
                vec![],
            ),
        );
        let usage = AttributeUsage::new();
        let host = HostCapabilities::default();
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        generate(&mut info, &arena, &params)
    }

    /// Validates that `bytes` is a structurally well-formed SPIR-V module:
    /// correct magic + a non-zero id bound, and an instruction stream whose
    /// per-instruction word counts tile the module exactly (no truncation or
    /// overrun). Much stronger than a magic-number check.
    fn validate_spirv(bytes: &[u8]) {
        assert!(
            bytes.len() >= 20 && bytes.len().is_multiple_of(4),
            "SPIR-V must be word-aligned and at least a 5-word header",
        );
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(words[0], 0x0723_0203, "bad SPIR-V magic number");
        assert!(words[3] > 0, "SPIR-V id bound must be > 0");

        // Walk the instruction stream (starts after the 5-word header).
        let mut i = 5;
        let mut instructions = 0;
        while i < words.len() {
            let word_count = (words[i] >> 16) as usize;
            assert!(
                word_count >= 1,
                "SPIR-V instruction word count must be >= 1"
            );
            i += word_count;
            instructions += 1;
        }
        assert_eq!(
            i,
            words.len(),
            "malformed SPIR-V: instruction stream does not end on a module boundary",
        );
        assert!(instructions > 0, "SPIR-V module contains no instructions");
    }

    fn graphics_defs(stage: ShaderStage) -> ShaderDefinitions {
        ShaderDefinitions::graphics(
            stage,
            crate::program::GpuGraphicsState::default(),
            false,
            0,
            OutputTopology::PointList,
            0,
        )
    }

    #[test]
    fn compute_shader_emits_valid_spirv() {
        validate_spirv(&gen_spirv(&ShaderDefinitions::compute(
            ShaderStage::Compute,
            1,
            1,
            1,
        )));
    }

    #[test]
    fn vertex_shader_emits_valid_spirv() {
        validate_spirv(&gen_spirv(&graphics_defs(ShaderStage::Vertex)));
    }

    #[test]
    fn fragment_shader_emits_valid_spirv() {
        validate_spirv(&gen_spirv(&graphics_defs(ShaderStage::Fragment)));
    }

    #[test]
    fn do_while_loop_reenters_parent_block_in_spirv() {
        // Regression test for retail corpus MismatchedTerminator panic when a
        // DoWhile block is inside an If (or followed by parent block terminator).
        let mut arena = AstArena::new();
        let mut info = StructuredProgramInfo::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let cond_if = arena.alloc_operand(crate::ir::OperandType::Constant, 1);
        arena.operand_mut(cond_if).var_type = AggregateType::BOOL;
        let if_block = arena.alloc_block(AstBlockType::If, Some(cond_if));
        let cond_loop = arena.alloc_operand(crate::ir::OperandType::Constant, 0);
        arena.operand_mut(cond_loop).var_type = AggregateType::BOOL;
        let loop_block = arena.alloc_block(AstBlockType::DoWhile, Some(cond_loop));
        arena.block_add(if_block, loop_block);
        arena.block_add(main_block, if_block);

        info.functions.push(
            crate::structured_ir::structured_function::StructuredFunction::new(
                main_block,
                "main".to_string(),
                AggregateType::VOID,
                vec![],
                vec![],
            ),
        );
        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let usage = AttributeUsage::new();
        let host = HostCapabilities::default();
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let bytes = generate(&mut info, &arena, &params);
        validate_spirv(&bytes);
    }

    #[test]
    fn image_load_swizzle_mask_uses_popcount_and_preserves_vector_type() {
        // Regression test for Fix #82 (Super Mario Party Forward+ tiled lighting):
        // `gen_image_load` must compute the result vector width from the popcount
        // of the 4-bit component mask (not the raw mask value) and return
        // `swizzled_type` (not scalar `component_type`), avoiding an illegal
        // scalar-to-vector `OpBitcast` (32-bit -> 128-bit) and preserving `.y/.z/.w`.
        use crate::enums::{SamplerType, TextureFormat, TextureUsageFlags};
        use crate::ir::{Instruction, OperandType, TextureFlags};
        use crate::structured_ir::TextureDefinition;

        let build_and_collect_ops = |mask: i32, dst_type: AggregateType| -> Vec<(u16, Vec<u32>)> {
            let mut arena = AstArena::new();
            let mut info = StructuredProgramInfo::new();
            let main_block = arena.alloc_block(AstBlockType::Main, None);

            let cx = arena.alloc_operand(OperandType::Constant, 0);
            arena.operand_mut(cx).var_type = AggregateType::S32;
            let cy = arena.alloc_operand(OperandType::Constant, 0);
            arena.operand_mut(cy).var_type = AggregateType::S32;
            let load_op = arena.alloc_texture_operation(
                Instruction::IMAGE_LOAD,
                SamplerType::TEXTURE_2D,
                TextureFormat::R8G8B8A8Uint,
                TextureFlags::empty(),
                3,
                0,
                0,
                0,
                mask,
                vec![cx, cy],
                2,
            );
            let dst = arena.alloc_operand(OperandType::LocalVariable, 0);
            arena.operand_mut(dst).var_type = dst_type;
            let asg = arena.alloc_assignment(dst, load_op);
            arena.block_add(main_block, asg);

            let mut func = crate::structured_ir::structured_function::StructuredFunction::new(
                main_block,
                "main".to_string(),
                AggregateType::VOID,
                vec![],
                vec![],
            );
            func.locals.insert(dst);
            info.functions.push(func);

            let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
            let usage = AttributeUsage::new();
            let host = HostCapabilities::default();
            let mut props = ShaderProperties::new();
            props.add_or_update_image(TextureDefinition::new(
                3,
                0,
                1,
                false,
                "img0".to_string(),
                SamplerType::TEXTURE_2D,
                TextureFormat::R8G8B8A8Uint,
                TextureUsageFlags::empty(),
            ));
            let params = CodeGenParameters {
                attribute_usage: &usage,
                definitions: &defs,
                properties: &props,
                host_capabilities: &host,
                target_api: TargetApi::Vulkan,
            };
            let bytes = generate(&mut info, &arena, &params);
            validate_spirv(&bytes);
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut ops = Vec::new();
            let mut i = 5;
            while i < words.len() {
                let op = (words[i] & 0xFFFF) as u16;
                let len = (words[i] >> 16) as usize;
                ops.push((op, words[i + 1..i + len].to_vec()));
                i += len;
            }
            ops
        };

        // 1) Full 4-component mask (0b1111 = 15) into uvec4: must emit OpVectorShuffle
        //    [0, 1, 2, 3], NOT OpCompositeExtract, and ZERO OpBitcast.
        let ops_vec4 = build_and_collect_ops(0b1111, AggregateType::U32 | AggregateType::VECTOR4);
        assert!(
            ops_vec4.iter().any(|(op, _)| *op == 98),
            "expected OpImageRead"
        );
        assert!(
            ops_vec4
                .iter()
                .any(|(op, args)| *op == 79 && args.ends_with(&[0, 1, 2, 3])),
            "expected OpVectorShuffle [0, 1, 2, 3] for 4-component ImageLoad"
        );
        assert!(
            !ops_vec4.iter().any(|(op, _)| *op == 124),
            "uvec4 ImageLoad into uvec4 local must not emit OpBitcast"
        );

        // 2) Single non-X component mask (0b0100 = 4, `.z`) into scalar u32: must emit
        //    OpCompositeExtract lane 2 (NOT OpVectorShuffle with 4 elements).
        let ops_z = build_and_collect_ops(0b0100, AggregateType::U32);
        assert!(
            ops_z
                .iter()
                .any(|(op, args)| *op == 81 && args.last() == Some(&2)),
            "expected OpCompositeExtract lane 2 for 0b0100 ImageLoad"
        );
        assert!(
            !ops_z.iter().any(|(op, _)| *op == 79),
            "single-component ImageLoad must not emit OpVectorShuffle"
        );
    }
}
