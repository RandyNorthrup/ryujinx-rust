// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SPIR-V variable and resource declarations.
//!
//! Declares constant buffers, storage buffers, memories, samplers, images,
//! and shader inputs/outputs as SPIR-V global variables with the appropriate
//! decorations.

#![allow(clippy::too_many_lines)]
#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
#![allow(clippy::needless_pass_by_value)]

use crate::enums::AggregateType as EnumAggregateType;
use crate::enums::{BufferUsageFlags, SamplerType, ShaderStage, TextureFormat, TextureUsageFlags};
use crate::ir::{Instruction, IoVariable, OperandType, StorageKind};
use crate::structured_ir::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use crate::structured_ir::definitions::{BufferDefinition, BufferLayout, IoDefinition};
use crate::structured_ir::structured_function::StructuredFunction;
use crate::translation::aggregate_type::AggregateType;

use super::context::CodeGenContext;
use super::io_map;
use super::types::{ImageDeclaration, SamplerDeclaration};

use spv_generator::{Word, spirv};
use std::collections::{HashMap, HashSet};

// -----------------------------------------------------------------------
// Public entry points
// -----------------------------------------------------------------------

/// Declare function parameters in the current function block.
pub fn declare_parameters(context: &mut CodeGenContext<'_>, function: &StructuredFunction) {
    let mut arg_index = 0usize;
    for arg_type in &function.in_arguments {
        let spv_type = context.get_type(*arg_type, 1);
        let spv_arg = context.module.function_parameter(spv_type).expect("param");
        context.declare_argument(arg_index, spv_arg);
        arg_index += 1;
    }
    for arg_type in &function.out_arguments {
        let spv_type = context.get_type(*arg_type, 1);
        let ptr_type = context
            .module
            .type_pointer(None, spirv::StorageClass::Function, spv_type);
        let spv_arg = context.module.function_parameter(ptr_type).expect("param");
        context.declare_argument(arg_index, spv_arg);
        arg_index += 1;
    }
}

/// Declare local variables for the current function.
///
/// Single-assignment locals whose definition strictly dominates all uses and
/// whose address is never taken by a `CALL` out-parameter are promoted to
/// direct SPIR-V SSA values (skipping `OpVariable`/`OpStore`/`OpLoad`).
pub fn declare_locals(context: &mut CodeGenContext<'_>, function: &StructuredFunction) {
    let ssa_locals = compute_ssa_locals(context, function);
    context.set_ssa_locals(ssa_locals);

    let mut locals: Vec<NodeId> = function.locals.iter().copied().collect();
    locals.sort_unstable_by_key(|id| id.index());

    for local_id in locals {
        if context.is_ssa_local(local_id) {
            continue;
        }
        let var_type = context.arena.operand(local_id).var_type;
        let spv_type = context.get_type(var_type, 1);
        let ptr_type = context
            .module
            .type_pointer(None, spirv::StorageClass::Function, spv_type);
        let spv_local =
            context
                .module
                .variable(ptr_type, None, spirv::StorageClass::Function, None);
        context.declare_local(local_id, spv_local);
    }
}

/// Identifies locals in `function` that have a single assignment strictly
/// dominating every read and are never passed by pointer as an out-argument.
fn compute_ssa_locals(
    context: &CodeGenContext<'_>,
    function: &StructuredFunction,
) -> HashSet<NodeId> {
    let mut visible_defs = HashSet::new();
    let mut def_counts: HashMap<NodeId, usize> = HashMap::new();
    let mut disqualified = HashSet::new();

    visit_ssa_block(
        context.arena,
        context,
        function.main_block,
        &mut visible_defs,
        &mut def_counts,
        &mut disqualified,
    );

    function
        .locals
        .iter()
        .copied()
        .filter(|id| def_counts.get(id).copied() == Some(1) && !disqualified.contains(id))
        .collect()
}

fn visit_ssa_block(
    arena: &AstArena,
    context: &CodeGenContext<'_>,
    block: NodeId,
    visible_defs: &mut HashSet<NodeId>,
    def_counts: &mut HashMap<NodeId, usize>,
    disqualified: &mut HashSet<NodeId>,
) {
    let mut block_defs: Vec<NodeId> = Vec::new();

    for child in arena.block_children(block) {
        match arena.get(child) {
            AstNodeData::Assignment {
                destination,
                source,
            } => {
                let dest = *destination;
                let src = *source;
                visit_ssa_expr(arena, context, src, visible_defs, disqualified);
                if arena.is_operand(dest)
                    && arena.operand(dest).op_type == OperandType::LocalVariable
                {
                    let cnt = def_counts.entry(dest).or_insert(0);
                    *cnt += 1;
                    if *cnt > 1 {
                        disqualified.insert(dest);
                    }
                    if visible_defs.insert(dest) {
                        block_defs.push(dest);
                    }
                }
            }
            AstNodeData::Operation { .. } | AstNodeData::TextureOperation { .. } => {
                visit_ssa_expr(arena, context, child, visible_defs, disqualified);
            }
            AstNodeData::Block { .. } => match arena.block_type(child) {
                AstBlockType::If | AstBlockType::ElseIf => {
                    if let Some(cond) = arena.block_condition(child) {
                        visit_ssa_expr(arena, context, cond, visible_defs, disqualified);
                    }
                    visit_ssa_block(
                        arena,
                        context,
                        child,
                        visible_defs,
                        def_counts,
                        disqualified,
                    );
                }
                AstBlockType::Else | AstBlockType::Main => {
                    visit_ssa_block(
                        arena,
                        context,
                        child,
                        visible_defs,
                        def_counts,
                        disqualified,
                    );
                }
                AstBlockType::DoWhile | AstBlockType::While => {
                    visit_ssa_block(
                        arena,
                        context,
                        child,
                        visible_defs,
                        def_counts,
                        disqualified,
                    );
                    // Loop condition executes in `continue_target`, which early
                    // `continue` statements can reach before loop-body defs.
                    if let Some(cond) = arena.block_condition(child) {
                        visit_ssa_expr(arena, context, cond, visible_defs, disqualified);
                    }
                }
            },
            AstNodeData::Operand(_) | AstNodeData::Comment(_) => {}
        }
    }

    for id in block_defs {
        visible_defs.remove(&id);
    }
}

fn visit_ssa_expr(
    arena: &AstArena,
    context: &CodeGenContext<'_>,
    node: NodeId,
    visible_defs: &HashSet<NodeId>,
    disqualified: &mut HashSet<NodeId>,
) {
    match arena.get(node) {
        AstNodeData::Operand(op) => {
            if op.op_type == OperandType::LocalVariable && !visible_defs.contains(&node) {
                disqualified.insert(node);
            }
        }
        AstNodeData::Operation {
            inst,
            sources,
            sources_count,
            ..
        } => {
            if *inst == Instruction::CALL && !sources.is_empty() {
                let func_index = arena.operand(sources[0]).value as usize;
                let in_count = context.get_function(func_index).0.in_arguments.len();
                let in_end = (1 + in_count).min(sources.len());
                for &src in &sources[1..in_end] {
                    visit_ssa_expr(arena, context, src, visible_defs, disqualified);
                }
                for &out_src in &sources[in_end..] {
                    if arena.is_operand(out_src)
                        && arena.operand(out_src).op_type == OperandType::LocalVariable
                    {
                        disqualified.insert(out_src);
                    }
                }
            } else {
                let limit = (*sources_count).min(sources.len());
                for &src in &sources[..limit] {
                    visit_ssa_expr(arena, context, src, visible_defs, disqualified);
                }
                for &out_src in &sources[limit..] {
                    if arena.is_operand(out_src)
                        && arena.operand(out_src).op_type == OperandType::LocalVariable
                    {
                        disqualified.insert(out_src);
                    }
                }
            }
        }
        AstNodeData::TextureOperation {
            sources,
            sources_count,
            ..
        } => {
            let limit = (*sources_count).min(sources.len());
            for &src in &sources[..limit] {
                visit_ssa_expr(arena, context, src, visible_defs, disqualified);
            }
            for &out_src in &sources[limit..] {
                if arena.is_operand(out_src)
                    && arena.operand(out_src).op_type == OperandType::LocalVariable
                {
                    disqualified.insert(out_src);
                }
            }
        }
        _ => {}
    }
}

/// Declare all global resources and I/O variables.
pub fn declare_all(context: &mut CodeGenContext<'_>) {
    // Buffers
    let mut decorated_array_types: HashSet<Word> = HashSet::new();
    declare_constant_buffers(context, &mut decorated_array_types);
    declare_storage_buffers(context, &mut decorated_array_types);

    // Memories
    declare_memories(context, MemoryKind::Local, spirv::StorageClass::Private);
    declare_memories(context, MemoryKind::Shared, spirv::StorageClass::Workgroup);

    // Samplers and images
    declare_samplers(context);
    declare_images(context);

    // Inputs and outputs
    declare_inputs_and_outputs(context);
}

// -----------------------------------------------------------------------
// Memory declarations
// -----------------------------------------------------------------------

enum MemoryKind {
    Local,
    Shared,
}

fn declare_memories(
    context: &mut CodeGenContext<'_>,
    kind: MemoryKind,
    storage: spirv::StorageClass,
) {
    let memories = match kind {
        MemoryKind::Local => context.properties.local_memories(),
        MemoryKind::Shared => context.properties.shared_memories(),
    };

    // Collect keys to avoid borrow conflicts, excluding guest shared memories
    // that spilled to BDA while keeping internal native `Workgroup` variables.
    let mut entries: Vec<_> = memories
        .iter()
        .filter(|&(&id, _)| {
            !matches!(kind, MemoryKind::Shared) || !context.shared_mem_bda_layout.contains_key(&id)
        })
        .map(|(&id, m)| (id, m.mem_type, m.array_length))
        .collect();
    entries.sort_unstable_by_key(|&(id, _, _)| id);

    for (id, mem_type, array_length) in entries {
        let spv_type = context.get_type(mem_type, array_length);
        let ptr_type = context.module.type_pointer(None, storage, spv_type);
        let variable = context.module.variable(ptr_type, None, storage, None);
        // add_global_variable is a no-op in rspirv (auto-placed)
        context.module.add_global_variable(variable);

        match kind {
            MemoryKind::Local => {
                context.local_memories.insert(id, variable);
            }
            MemoryKind::Shared => {
                context.shared_memories.insert(id, variable);
            }
        }
    }
}

// -----------------------------------------------------------------------
// Buffer declarations (constant + storage)
// -----------------------------------------------------------------------

fn declare_constant_buffers(
    context: &mut CodeGenContext<'_>,
    decorated_array_types: &mut HashSet<Word>,
) {
    let mut buffers: Vec<_> = context
        .properties
        .constant_buffers()
        .values()
        .cloned()
        .collect();
    buffers.sort_unstable_by(|a, b| (a.set, a.binding, &a.name).cmp(&(b.set, b.binding, &b.name)));
    declare_buffers(context, &buffers, false, decorated_array_types);
}

fn declare_storage_buffers(
    context: &mut CodeGenContext<'_>,
    decorated_array_types: &mut HashSet<Word>,
) {
    let mut buffers: Vec<_> = context
        .properties
        .storage_buffers()
        .values()
        .cloned()
        .collect();
    buffers.sort_unstable_by(|a, b| (a.set, a.binding, &a.name).cmp(&(b.set, b.binding, &b.name)));
    declare_buffers(context, &buffers, true, decorated_array_types);
}

fn declare_buffers(
    context: &mut CodeGenContext<'_>,
    buffers: &[BufferDefinition],
    is_buffer: bool,
    decorated_array_types: &mut HashSet<Word>,
) {
    // Cache struct types per storage kind (`Block` vs `BufferBlock`), keyed by
    // `(field_types, field_offsets)`, and allocate new structs with
    // `type_struct_unique` so a UBO (`Block`) and an SSBO (`BufferBlock`) with
    // identical member types never deduplicate onto the same `OpTypeStruct` ID.
    let mut struct_types: HashMap<(Vec<Word>, Vec<i32>), Word> = HashMap::new();
    let writes_any_buffer = context.all_storage_buffers_written
        || context.uses_global_bda_write
        || !context.written_storage_buffers.is_empty()
        || buffers
            .iter()
            .any(|buffer| buffer.flags.contains(BufferUsageFlags::WRITE));

    for buffer in buffers {
        let set_index = if context.target_api == crate::translation::target::TargetApi::Vulkan {
            buffer.set
        } else {
            0
        };
        let alignment = if buffer.layout == BufferLayout::Std140 {
            16
        } else {
            4
        };
        let alignment_mask = alignment - 1;
        let mut offset = 0i32;

        let mut struct_field_types = Vec::with_capacity(buffer.buffer_type.fields.len());
        let mut struct_field_offsets = Vec::with_capacity(buffer.buffer_type.fields.len());

        for (field_index, field) in buffer.buffer_type.fields.iter().enumerate() {
            let field_size =
                (field.field_type.size_in_bytes() as i32 + alignment_mask) & !alignment_mask;

            struct_field_types.push(context.get_type(field.field_type, field.array_length));
            struct_field_offsets.push(offset);

            if field.field_type.contains(AggregateType::ARRAY) {
                let ft = struct_field_types[field_index];
                if decorated_array_types.insert(ft) {
                    context.module.decorate(
                        ft,
                        spirv::Decoration::ArrayStride,
                        &[spv_generator::dr::Operand::LiteralBit32(field_size as u32)],
                    );
                }
                offset += field_size * field.array_length;
            } else {
                offset += field_size;
            }
        }

        let key = (struct_field_types, struct_field_offsets);
        let struct_type = if let Some(&existing) = struct_types.get(&key) {
            existing
        } else {
            let struct_type = context.module.type_struct_unique(&key.0);
            let block_decoration = if is_buffer {
                spirv::Decoration::BufferBlock
            } else {
                spirv::Decoration::Block
            };
            context.module.decorate(struct_type, block_decoration, &[]);

            for (field_index, &field_offset) in key.1.iter().enumerate() {
                context.module.member_decorate(
                    struct_type,
                    field_index as u32,
                    spirv::Decoration::Offset,
                    &[spv_generator::dr::Operand::LiteralBit32(
                        field_offset as u32,
                    )],
                );
            }
            struct_types.insert(key, struct_type);
            struct_type
        };

        let ptr_type = context
            .module
            .type_pointer(None, spirv::StorageClass::Uniform, struct_type);
        let variable = context
            .module
            .variable(ptr_type, None, spirv::StorageClass::Uniform, None);

        context.module.name(variable, &buffer.name);
        context.module.decorate(
            variable,
            spirv::Decoration::DescriptorSet,
            &[spv_generator::dr::Operand::LiteralBit32(set_index as u32)],
        );
        context.module.decorate(
            variable,
            spirv::Decoration::Binding,
            &[spv_generator::dr::Operand::LiteralBit32(
                buffer.binding as u32,
            )],
        );
        if is_buffer {
            let is_written = buffer.flags.contains(BufferUsageFlags::WRITE)
                || context.written_storage_buffers.contains(&buffer.binding)
                || context.all_storage_buffers_written
                || context.uses_global_bda_write;
            if !is_written {
                context
                    .module
                    .decorate(variable, spirv::Decoration::NonWritable, &[]);
                // The guest can bind the same memory twice, so the writes of another
                // buffer may have to be visible in this one.
                if !writes_any_buffer {
                    context
                        .module
                        .decorate(variable, spirv::Decoration::Restrict, &[]);
                }
            } else if context.uses_atomics_or_membar {
                context
                    .module
                    .decorate(variable, spirv::Decoration::Coherent, &[]);
            }
        }
        context.module.add_global_variable(variable);

        if is_buffer {
            context.storage_buffers.insert(buffer.binding, variable);
        } else {
            context.constant_buffers.insert(buffer.binding, variable);
        }
    }
}

// -----------------------------------------------------------------------
// Sampler declarations
// -----------------------------------------------------------------------

fn declare_samplers(context: &mut CodeGenContext<'_>) {
    let mut samplers: Vec<_> = context.properties.textures().values().cloned().collect();
    samplers.sort_unstable_by_key(|s| (s.set, s.binding));
    for sampler in &samplers {
        let set_index = if context.target_api == crate::translation::target::TargetApi::Vulkan {
            sampler.set
        } else {
            0
        };

        let (image_type, sampled_image_type, is_plain_image) =
            if sampler.sampler_type == SamplerType::NONE {
                let s = context.module.type_sampler();
                (s, s, true)
            } else {
                let dim = sampler_type_to_dim(sampler.sampler_type);
                let fp32_ty = context.type_fp32();

                let img_type = context.module.type_image(
                    fp32_ty,
                    dim,
                    u32::from(sampler.sampler_type.is_shadow()),
                    u32::from(sampler.sampler_type.is_array()),
                    u32::from(sampler.sampler_type.is_multisample()),
                    1, // sampled
                    spirv::ImageFormat::Unknown,
                    None,
                );

                // Vulkan forbids `OpTypeSampledImage` wrapping `DimBuffer`
                // (`VUID-StandaloneSpirv-OpTypeImage-04656`).
                if dim == spirv::Dim::DimBuffer {
                    (img_type, img_type, true)
                } else {
                    let sampled_img = context.module.type_sampled_image(img_type);
                    (img_type, sampled_img, sampler.separate)
                }
            };

        let sampled_or_separate = if is_plain_image {
            image_type
        } else {
            sampled_image_type
        };

        let ptr_type = context.module.type_pointer(
            None,
            spirv::StorageClass::UniformConstant,
            sampled_or_separate,
        );
        let use_runtime_array = sampler.array_length == 0
            || (context.target_api == crate::translation::target::TargetApi::Vulkan
                && set_index >= 4
                && sampler.array_length > 8192);
        let array_ptr_type = if use_runtime_array {
            let arr = context.module.type_runtime_array(sampled_or_separate);
            context
                .module
                .type_pointer(None, spirv::StorageClass::UniformConstant, arr)
        } else if sampler.array_length != 1 {
            let u32_ty = context.type_u32();
            let len_const = context
                .module
                .constant_bit32(u32_ty, sampler.array_length as u32);
            let arr = context.module.type_array(sampled_or_separate, len_const);
            context
                .module
                .type_pointer(None, spirv::StorageClass::UniformConstant, arr)
        } else {
            ptr_type
        };

        let variable = context.module.variable(
            array_ptr_type,
            None,
            spirv::StorageClass::UniformConstant,
            None,
        );

        context.samplers.insert(
            crate::descriptors::SetBindingPair::new(sampler.set, sampler.binding),
            SamplerDeclaration {
                image_type,
                sampled_image_type,
                sampled_image_pointer_type: ptr_type,
                image: variable,
                is_indexed: sampler.array_length != 1,
                is_plain_image,
            },
        );
        context.samplers_types.insert(
            crate::descriptors::SetBindingPair::new(sampler.set, sampler.binding),
            sampler.sampler_type,
        );

        context.module.name(variable, &sampler.name);
        context.module.decorate(
            variable,
            spirv::Decoration::DescriptorSet,
            &[spv_generator::dr::Operand::LiteralBit32(set_index as u32)],
        );
        context.module.decorate(
            variable,
            spirv::Decoration::Binding,
            &[spv_generator::dr::Operand::LiteralBit32(
                sampler.binding as u32,
            )],
        );
        context.module.add_global_variable(variable);
    }
}

// -----------------------------------------------------------------------
// Image declarations
// -----------------------------------------------------------------------

fn declare_images(context: &mut CodeGenContext<'_>) {
    let mut images: Vec<_> = context.properties.images().values().cloned().collect();
    images.sort_unstable_by_key(|i| (i.set, i.binding));
    for image in &images {
        let set_index = if context.target_api == crate::translation::target::TargetApi::Vulkan {
            image.set
        } else {
            0
        };

        let dim = sampler_type_to_dim(image.sampler_type);
        let component_agg = enum_aggregate_to_bitflag(image.format.component_type());
        let component_type = context.get_type(component_agg, 1);

        let img_type = context.module.type_image(
            component_type,
            dim,
            u32::from(image.sampler_type.is_shadow()),
            u32::from(image.sampler_type.is_array()),
            u32::from(image.sampler_type.is_multisample()),
            2, // ReadWrite
            get_image_format(image.format),
            None,
        );

        let ptr_type =
            context
                .module
                .type_pointer(None, spirv::StorageClass::UniformConstant, img_type);
        let use_runtime_array = image.array_length == 0
            || (context.target_api == crate::translation::target::TargetApi::Vulkan
                && set_index >= 4
                && image.array_length > 8192);
        let array_ptr_type = if use_runtime_array {
            let arr = context.module.type_runtime_array(img_type);
            context
                .module
                .type_pointer(None, spirv::StorageClass::UniformConstant, arr)
        } else if image.array_length != 1 {
            let u32_ty = context.type_u32();
            let len_const = context
                .module
                .constant_bit32(u32_ty, image.array_length as u32);
            let arr = context.module.type_array(img_type, len_const);
            context
                .module
                .type_pointer(None, spirv::StorageClass::UniformConstant, arr)
        } else {
            ptr_type
        };

        let variable = context.module.variable(
            array_ptr_type,
            None,
            spirv::StorageClass::UniformConstant,
            None,
        );

        context.images.insert(
            crate::descriptors::SetBindingPair::new(image.set, image.binding),
            ImageDeclaration {
                image_type: img_type,
                image_pointer_type: ptr_type,
                image: variable,
                is_indexed: image.array_length != 1,
            },
        );

        context.module.name(variable, &image.name);
        context.module.decorate(
            variable,
            spirv::Decoration::DescriptorSet,
            &[spv_generator::dr::Operand::LiteralBit32(set_index as u32)],
        );
        context.module.decorate(
            variable,
            spirv::Decoration::Binding,
            &[spv_generator::dr::Operand::LiteralBit32(
                image.binding as u32,
            )],
        );

        if image.flags.contains(TextureUsageFlags::IMAGE_COHERENT) {
            context
                .module
                .decorate(variable, spirv::Decoration::Coherent, &[]);
        }

        let pair = crate::descriptors::SetBindingPair::new(image.set, image.binding);
        let is_written = image.flags.contains(TextureUsageFlags::IMAGE_STORE)
            || context.written_images.contains(&pair);
        let is_read = context.read_images.contains(&pair);
        if !is_written {
            context
                .module
                .decorate(variable, spirv::Decoration::NonWritable, &[]);
        }
        if !is_read && image.format.is_unknown() {
            context
                .module
                .decorate(variable, spirv::Decoration::NonReadable, &[]);
        }

        context.module.add_global_variable(variable);
    }
}

// -----------------------------------------------------------------------
// I/O declarations
// -----------------------------------------------------------------------

fn declare_inputs_and_outputs(context: &mut CodeGenContext<'_>) {
    let mut first_location = i32::MAX;

    // Collect io_definitions upfront in deterministic order to avoid borrow conflicts.
    let mut io_defs: Vec<IoDefinition> = context.info.io_definitions.iter().copied().collect();
    io_defs.sort_unstable_by_key(|d| {
        (
            d.storage_kind as u8,
            d.io_variable as u8,
            d.location,
            d.component,
        )
    });

    if context.definitions.stage == ShaderStage::Fragment && context.definitions.dual_source_blend()
    {
        for io_def in &io_defs {
            if io_def.io_variable == IoVariable::FragmentOutputColor
                && io_def.location < first_location
            {
                first_location = io_def.location;
            }
        }
    }

    for io_def in &io_defs {
        let mut iq = crate::translation::shader_header::PixelImap::Unused;

        if context.definitions.stage == ShaderStage::Fragment {
            if io_def.io_variable == IoVariable::UserDefined {
                if let Some(imap) = context.definitions.imap_types.get(io_def.location as usize) {
                    iq = imap.first_used_type();
                }
            } else if let Some((_, var_type)) = io_map::get_spirv_built_in(io_def.io_variable) {
                let elem_type = var_type & AggregateType::ELEMENT_TYPE_MASK;
                if elem_type == AggregateType::S32 || elem_type == AggregateType::U32 {
                    iq = crate::translation::shader_header::PixelImap::Constant;
                }
            }
        } else if io_map::is_per_vertex_built_in(io_def.io_variable) {
            continue;
        }

        let is_output = io_def.storage_kind.is_output();
        let is_per_patch = io_def.storage_kind.is_per_patch();

        declare_input_or_output(context, io_def, is_output, is_per_patch, iq, first_location);
    }

    declare_per_vertex_block(context);
}

fn declare_per_vertex_block(context: &mut CodeGenContext<'_>) {
    let stage = context.definitions.stage;
    if !stage.is_vtg() {
        return;
    }

    // Input per-vertex block (non-vertex stages)
    if stage != ShaderStage::Vertex {
        let struct_type = create_per_vertex_struct_type(context);
        let array_size = if stage == ShaderStage::Geometry {
            context.definitions.input_topology().input_vertex_count()
        } else {
            32
        };
        let u32_ty = context.type_u32();
        let len_const = context.module.constant_bit32(u32_ty, array_size);
        let arr_type = context.module.type_array(struct_type, len_const);
        let ptr_type = context
            .module
            .type_pointer(None, spirv::StorageClass::Input, arr_type);
        let variable = context
            .module
            .variable(ptr_type, None, spirv::StorageClass::Input, None);

        context.module.name(variable, "gl_in");
        context.module.add_global_variable(variable);
        context.inputs.insert(
            IoDefinition::simple(StorageKind::Input, IoVariable::Position),
            variable,
        );

        if stage == ShaderStage::Geometry
            && context.definitions.gp_passthrough
            && context
                .host_capabilities
                .supports_geometry_shader_passthrough
        {
            for i in 0..3u32 {
                context.module.member_decorate(
                    struct_type,
                    i,
                    spirv::Decoration::PassthroughNV,
                    &[],
                );
            }
        }
    }

    // Output per-vertex block
    let out_struct = create_per_vertex_struct_type(context);

    // Transform-feedback member decorations for gl_Position, gl_PointSize, gl_ClipDistance.
    for (io_var, field_index) in [
        (IoVariable::Position, 0u32),
        (IoVariable::PointSize, 1u32),
        (IoVariable::ClipDistance, 2u32),
    ] {
        let definitions = &context.definitions;
        let tf = if io_var == IoVariable::ClipDistance {
            definitions.try_get_clip_distance_transform_feedback_output()
        } else {
            definitions.try_get_transform_feedback_output(io_var, 0, 0)
        };
        if let Some(tf) = tf {
            context.module.member_decorate(
                out_struct,
                field_index,
                spirv::Decoration::XfbBuffer,
                &[spv_generator::dr::Operand::LiteralBit32(
                    u32::try_from(tf.buffer).unwrap_or(0),
                )],
            );
            context.module.member_decorate(
                out_struct,
                field_index,
                spirv::Decoration::XfbStride,
                &[spv_generator::dr::Operand::LiteralBit32(
                    u32::try_from(tf.stride).unwrap_or(0),
                )],
            );
            context.module.member_decorate(
                out_struct,
                field_index,
                spirv::Decoration::Offset,
                &[spv_generator::dr::Operand::LiteralBit32(
                    u32::try_from(tf.offset).unwrap_or(0),
                )],
            );
        }
    }

    let out_array_type = if stage == ShaderStage::TessellationControl {
        let u32_ty = context.type_u32();
        let len = context.module.constant_bit32(
            u32_ty,
            context.definitions.threads_per_input_primitive as u32,
        );
        context.module.type_array(out_struct, len)
    } else {
        out_struct
    };

    let ptr_type = context
        .module
        .type_pointer(None, spirv::StorageClass::Output, out_array_type);
    let variable = context
        .module
        .variable(ptr_type, None, spirv::StorageClass::Output, None);

    context.module.add_global_variable(variable);
    context.outputs.insert(
        IoDefinition::simple(StorageKind::Output, IoVariable::Position),
        variable,
    );
}

/// Returns whether the `Invariant` decoration of positions is forced for testing.
fn is_invariant_forced() -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| std::env::var("RYUJINX_TEST_INVARIANT").as_deref() == Ok("1"))
}

fn create_per_vertex_struct_type(context: &mut CodeGenContext<'_>) -> Word {
    let fp32_ty = context.type_fp32();
    let vec4_fp32 = context.module.type_vector(fp32_ty, 4);
    let u32_ty = context.type_u32();
    let arr8 = {
        let len = context.module.constant_bit32(u32_ty, 8);
        context.module.type_array(fp32_ty, len)
    };

    // Only declare `gl_ClipDistance[8]` (never `gl_CullDistance`) because
    // Maxwell/Ampere shaders never emit `BuiltIn::CullDistance` and Vulkan's
    // `maxCombinedClipAndCullDistances` is 8 on Intel/baseline GPUs
    // (`VUID-RuntimeSpirv-maxCombinedClipAndCullDistances-00710`).
    //
    // Allocate a unique `OpTypeStruct` ID so input `gl_in` and output
    // `gl_PerVertex` in Geometry / TCS / TES stages never alias onto the same
    // ID (which would emit duplicate `OpDecorate <id> Block` and leak
    // `PassthroughNV` / `XfbBuffer` decorations across input and output).
    let struct_type = context
        .module
        .type_struct_unique([vec4_fp32, fp32_ty, arr8]);

    context.module.name(struct_type, "gl_PerVertex");
    context.module.member_name(struct_type, 0, "gl_Position");
    context.module.member_name(struct_type, 1, "gl_PointSize");
    context
        .module
        .member_name(struct_type, 2, "gl_ClipDistance");

    context
        .module
        .decorate(struct_type, spirv::Decoration::Block, &[]);

    if context.host_capabilities.reduced_precision || is_invariant_forced() {
        context
            .module
            .member_decorate(struct_type, 0, spirv::Decoration::Invariant, &[]);
    }

    context.module.member_decorate(
        struct_type,
        0,
        spirv::Decoration::BuiltIn,
        &[spv_generator::dr::Operand::LiteralBit32(
            spirv::BuiltIn::Position as u32,
        )],
    );
    context.module.member_decorate(
        struct_type,
        1,
        spirv::Decoration::BuiltIn,
        &[spv_generator::dr::Operand::LiteralBit32(
            spirv::BuiltIn::PointSize as u32,
        )],
    );
    context.module.member_decorate(
        struct_type,
        2,
        spirv::Decoration::BuiltIn,
        &[spv_generator::dr::Operand::LiteralBit32(
            spirv::BuiltIn::ClipDistance as u32,
        )],
    );

    struct_type
}

fn declare_input_or_output(
    context: &mut CodeGenContext<'_>,
    io_def: &IoDefinition,
    is_output: bool,
    is_per_patch: bool,
    iq: crate::translation::shader_header::PixelImap,
    first_location: i32,
) {
    let io_variable = io_def.io_variable;
    let storage_class = if is_output {
        spirv::StorageClass::Output
    } else {
        spirv::StorageClass::Input
    };

    let is_built_in;
    let mut built_in = spirv::BuiltIn::Position; // default placeholder
    let var_type;
    let mut effective_storage_class = storage_class;

    if io_variable == IoVariable::UserDefined {
        var_type = context
            .definitions
            .get_user_defined_type(io_def.location as usize, is_output);
        is_built_in = false;
    } else if io_variable == IoVariable::FragmentOutputColor {
        var_type = context
            .definitions
            .get_fragment_output_color_type(io_def.location as usize);
        is_built_in = false;
    } else if let Some((bi, vt)) = io_map::get_spirv_built_in(io_variable) {
        built_in = bi;
        var_type = vt;
        is_built_in = true;
    } else {
        // Legacy OpenGL compatibility I/O variables (e.g. BackColorSpecular,
        // FrontColorDiffuse, FogCoord, TextureCoord) have no Vulkan SPIR-V
        // BuiltIn equivalent. Emit a Private variable so reads yield zero and
        // writes remain valid SPIR-V instead of panicking.
        effective_storage_class = spirv::StorageClass::Private;
        var_type = match io_variable {
            IoVariable::FogCoord => AggregateType::FP32,
            _ => AggregateType::VECTOR4 | AggregateType::FP32,
        };
        is_built_in = false;
    }

    let has_component = context
        .definitions
        .has_per_location_input_or_output_component(
            io_variable,
            io_def.location,
            io_def.component,
            is_output,
        );

    let final_var_type = if has_component {
        var_type & AggregateType::ELEMENT_TYPE_MASK
    } else {
        var_type
    };

    let array_len = io_map::get_spirv_built_in_array_length(io_variable);
    let mut spv_type = context.get_type(final_var_type, array_len);

    if !is_per_patch && io_map::is_per_vertex(io_variable, context.definitions.stage, is_output) {
        let arr_size = if context.definitions.stage == ShaderStage::Geometry {
            context.definitions.input_topology().input_vertex_count()
        } else {
            32
        };
        let u32_ty = context.type_u32();
        let len_const = context.module.constant_bit32(u32_ty, arr_size);
        spv_type = context.module.type_array(spv_type, len_const);
    }

    if context.definitions.stage == ShaderStage::TessellationControl && is_output && !is_per_patch {
        let u32_ty = context.type_u32();
        let len = context.module.constant_bit32(
            u32_ty,
            context.definitions.threads_per_input_primitive as u32,
        );
        spv_type = context.module.type_array(spv_type, len);
    }

    let ptr_type = context
        .module
        .type_pointer(None, effective_storage_class, spv_type);
    let spv_var = context
        .module
        .variable(ptr_type, None, effective_storage_class, None);

    // Decorations
    if is_built_in {
        if is_per_patch {
            context
                .module
                .decorate(spv_var, spirv::Decoration::Patch, &[]);
        }
        if (context.host_capabilities.reduced_precision || is_invariant_forced())
            && io_variable == IoVariable::Position
        {
            context
                .module
                .decorate(spv_var, spirv::Decoration::Invariant, &[]);
        }
        context.module.decorate(
            spv_var,
            spirv::Decoration::BuiltIn,
            &[spv_generator::dr::Operand::LiteralBit32(built_in as u32)],
        );
    } else if is_per_patch {
        context
            .module
            .decorate(spv_var, spirv::Decoration::Patch, &[]);
        if io_variable == IoVariable::UserDefined {
            let location = context
                .attribute_usage
                .get_per_patch_attribute_location(io_def.location);
            context.module.decorate(
                spv_var,
                spirv::Decoration::Location,
                &[spv_generator::dr::Operand::LiteralBit32(location as u32)],
            );
        }
    } else if io_variable == IoVariable::UserDefined {
        context.module.decorate(
            spv_var,
            spirv::Decoration::Location,
            &[spv_generator::dr::Operand::LiteralBit32(
                io_def.location as u32,
            )],
        );
        if has_component {
            context.module.decorate(
                spv_var,
                spirv::Decoration::Component,
                &[spv_generator::dr::Operand::LiteralBit32(
                    io_def.component as u32,
                )],
            );
        }
        if !is_output
            && !is_per_patch
            && (context.attribute_usage.passthrough_attributes & (1 << io_def.location)) != 0
            && context
                .host_capabilities
                .supports_geometry_shader_passthrough
        {
            context
                .module
                .decorate(spv_var, spirv::Decoration::PassthroughNV, &[]);
        }
    } else if io_variable == IoVariable::FragmentOutputColor {
        let location = io_def.location;
        if context.definitions.stage == ShaderStage::Fragment
            && context.definitions.dual_source_blend()
        {
            let index = location - first_location;
            if (index as u32) < 2 {
                context.module.decorate(
                    spv_var,
                    spirv::Decoration::Location,
                    &[spv_generator::dr::Operand::LiteralBit32(
                        first_location as u32,
                    )],
                );
                context.module.decorate(
                    spv_var,
                    spirv::Decoration::Index,
                    &[spv_generator::dr::Operand::LiteralBit32(index as u32)],
                );
            } else {
                context.module.decorate(
                    spv_var,
                    spirv::Decoration::Location,
                    &[spv_generator::dr::Operand::LiteralBit32(location as u32)],
                );
            }
        } else {
            context.module.decorate(
                spv_var,
                spirv::Decoration::Location,
                &[spv_generator::dr::Operand::LiteralBit32(location as u32)],
            );
        }
    }

    if !is_output && effective_storage_class != spirv::StorageClass::Private {
        match iq {
            crate::translation::shader_header::PixelImap::Constant => {
                context
                    .module
                    .decorate(spv_var, spirv::Decoration::Flat, &[]);
            }
            crate::translation::shader_header::PixelImap::ScreenLinear => {
                context
                    .module
                    .decorate(spv_var, spirv::Decoration::NoPerspective, &[]);
            }
            crate::translation::shader_header::PixelImap::Unused
            | crate::translation::shader_header::PixelImap::Perspective => {}
        }
    } else if let Some(tf) = context.definitions.try_get_transform_feedback_output(
        io_variable,
        io_def.location,
        io_def.component,
    ) {
        context.module.decorate(
            spv_var,
            spirv::Decoration::XfbBuffer,
            &[spv_generator::dr::Operand::LiteralBit32(
                u32::try_from(tf.buffer).unwrap_or(0),
            )],
        );
        context.module.decorate(
            spv_var,
            spirv::Decoration::XfbStride,
            &[spv_generator::dr::Operand::LiteralBit32(
                u32::try_from(tf.stride).unwrap_or(0),
            )],
        );
        context.module.decorate(
            spv_var,
            spirv::Decoration::Offset,
            &[spv_generator::dr::Operand::LiteralBit32(
                u32::try_from(tf.offset).unwrap_or(0),
            )],
        );
    }

    if effective_storage_class != spirv::StorageClass::Private {
        context.module.add_global_variable(spv_var);
    }

    let dict = if is_per_patch {
        if is_output {
            &mut context.outputs_per_patch
        } else {
            &mut context.inputs_per_patch
        }
    } else if is_output {
        &mut context.outputs
    } else {
        &mut context.inputs
    };
    dict.insert(*io_def, spv_var);
}

// -----------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------

const fn enum_aggregate_to_bitflag(t: EnumAggregateType) -> AggregateType {
    match t {
        EnumAggregateType::Void => AggregateType::VOID,
        EnumAggregateType::Bool => AggregateType::BOOL,
        EnumAggregateType::FP32 => AggregateType::FP32,
        EnumAggregateType::FP64 => AggregateType::FP64,
        EnumAggregateType::S32 => AggregateType::S32,
        EnumAggregateType::U32 => AggregateType::U32,
    }
}

fn sampler_type_to_dim(sampler_type: SamplerType) -> spirv::Dim {
    let base = SamplerType::from_bits(sampler_type.base_type());
    match base {
        SamplerType::TEXTURE_1D => spirv::Dim::Dim1D,
        SamplerType::TEXTURE_2D => spirv::Dim::Dim2D,
        SamplerType::TEXTURE_3D => spirv::Dim::Dim3D,
        SamplerType::TEXTURE_CUBE => spirv::Dim::DimCube,
        SamplerType::TEXTURE_BUFFER => spirv::Dim::DimBuffer,
        other => panic!("invalid sampler type base {other:?}"),
    }
}

#[allow(clippy::too_many_lines)]
const fn get_image_format(format: TextureFormat) -> spirv::ImageFormat {
    match format {
        TextureFormat::Unknown | TextureFormat::UnknownUint | TextureFormat::UnknownSint => {
            spirv::ImageFormat::Unknown
        }
        TextureFormat::R8Unorm => spirv::ImageFormat::R8,
        TextureFormat::R8Snorm => spirv::ImageFormat::R8Snorm,
        TextureFormat::R8Uint => spirv::ImageFormat::R8ui,
        TextureFormat::R8Sint => spirv::ImageFormat::R8i,
        TextureFormat::R16Float => spirv::ImageFormat::R16f,
        TextureFormat::R16Unorm => spirv::ImageFormat::R16,
        TextureFormat::R16Snorm => spirv::ImageFormat::R16Snorm,
        TextureFormat::R16Uint => spirv::ImageFormat::R16ui,
        TextureFormat::R16Sint => spirv::ImageFormat::R16i,
        TextureFormat::R32Float => spirv::ImageFormat::R32f,
        TextureFormat::R32Uint => spirv::ImageFormat::R32ui,
        TextureFormat::R32Sint => spirv::ImageFormat::R32i,
        TextureFormat::R8G8Unorm => spirv::ImageFormat::Rg8,
        TextureFormat::R8G8Snorm => spirv::ImageFormat::Rg8Snorm,
        TextureFormat::R8G8Uint => spirv::ImageFormat::Rg8ui,
        TextureFormat::R8G8Sint => spirv::ImageFormat::Rg8i,
        TextureFormat::R16G16Float => spirv::ImageFormat::Rg16f,
        TextureFormat::R16G16Unorm => spirv::ImageFormat::Rg16,
        TextureFormat::R16G16Snorm => spirv::ImageFormat::Rg16Snorm,
        TextureFormat::R16G16Uint => spirv::ImageFormat::Rg16ui,
        TextureFormat::R16G16Sint => spirv::ImageFormat::Rg16i,
        TextureFormat::R32G32Float => spirv::ImageFormat::Rg32f,
        TextureFormat::R32G32Uint => spirv::ImageFormat::Rg32ui,
        TextureFormat::R32G32Sint => spirv::ImageFormat::Rg32i,
        TextureFormat::R8G8B8A8Unorm => spirv::ImageFormat::Rgba8,
        TextureFormat::R8G8B8A8Snorm => spirv::ImageFormat::Rgba8Snorm,
        TextureFormat::R8G8B8A8Uint => spirv::ImageFormat::Rgba8ui,
        TextureFormat::R8G8B8A8Sint => spirv::ImageFormat::Rgba8i,
        TextureFormat::R16G16B16A16Float => spirv::ImageFormat::Rgba16f,
        TextureFormat::R16G16B16A16Unorm => spirv::ImageFormat::Rgba16,
        TextureFormat::R16G16B16A16Snorm => spirv::ImageFormat::Rgba16Snorm,
        TextureFormat::R16G16B16A16Uint => spirv::ImageFormat::Rgba16ui,
        TextureFormat::R16G16B16A16Sint => spirv::ImageFormat::Rgba16i,
        TextureFormat::R32G32B32A32Float => spirv::ImageFormat::Rgba32f,
        TextureFormat::R32G32B32A32Uint => spirv::ImageFormat::Rgba32ui,
        TextureFormat::R32G32B32A32Sint => spirv::ImageFormat::Rgba32i,
        TextureFormat::R10G10B10A2Unorm => spirv::ImageFormat::Rgb10A2,
        TextureFormat::R10G10B10A2Uint => spirv::ImageFormat::Rgb10a2ui,
        TextureFormat::R11G11B10Float => spirv::ImageFormat::R11fG11fB10f,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::parameters::CodeGenParameters;
    use crate::codegen::spirv::generate;
    use crate::enums::OutputTopology;
    use crate::program::GpuGraphicsState;
    use crate::structured_ir::definitions::{StructureField, StructureType};
    use crate::structured_ir::shader_properties::ShaderProperties;
    use crate::structured_ir::structured_program_info::StructuredProgramInfo;
    use crate::translation::attribute_usage::AttributeUsage;
    use crate::translation::host_capabilities::HostCapabilities;
    use crate::translation::shader_definitions::ShaderDefinitions;
    use crate::translation::target::TargetApi;
    use crate::translation::transform_feedback_output::TransformFeedbackOutput;

    struct ParsedSpirv {
        names: HashMap<Word, String>,
        structs: HashMap<Word, Vec<Word>>,
        arrays: HashMap<Word, Word>,
        pointers: HashMap<Word, (u32, Word)>,
        variables: Vec<(Word, Word, u32)>,
        decorations: Vec<(Word, u32, Vec<u32>)>,
        member_decorations: Vec<(Word, u32, u32, Vec<u32>)>,
    }

    fn parse_spirv(bytes: &[u8]) -> ParsedSpirv {
        assert_eq!(bytes.len() % 4, 0);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(words[0], 0x0723_0203, "invalid SPIR-V magic");

        let mut parsed = ParsedSpirv {
            names: HashMap::new(),
            structs: HashMap::new(),
            arrays: HashMap::new(),
            pointers: HashMap::new(),
            variables: Vec::new(),
            decorations: Vec::new(),
            member_decorations: Vec::new(),
        };

        let mut i = 5;
        while i < words.len() {
            let op = words[i] & 0xFFFF;
            let len = (words[i] >> 16) as usize;
            let args = &words[i + 1..i + len];
            match op {
                x if x == spirv::Op::Name as u32 => {
                    let target = args[0];
                    let mut raw = Vec::new();
                    for &w in &args[1..] {
                        for b in w.to_le_bytes() {
                            if b == 0 {
                                break;
                            }
                            raw.push(b);
                        }
                    }
                    parsed
                        .names
                        .insert(target, String::from_utf8_lossy(&raw).into_owned());
                }
                x if x == spirv::Op::TypeStruct as u32 => {
                    parsed.structs.insert(args[0], args[1..].to_vec());
                }
                x if x == spirv::Op::TypeArray as u32 => {
                    parsed.arrays.insert(args[0], args[1]);
                }
                x if x == spirv::Op::TypePointer as u32 => {
                    parsed.pointers.insert(args[0], (args[1], args[2]));
                }
                x if x == spirv::Op::Variable as u32 => {
                    parsed.variables.push((args[1], args[0], args[2]));
                }
                x if x == spirv::Op::Decorate as u32 => {
                    parsed
                        .decorations
                        .push((args[0], args[1], args[2..].to_vec()));
                }
                x if x == spirv::Op::MemberDecorate as u32 => {
                    parsed
                        .member_decorations
                        .push((args[0], args[1], args[2], args[3..].to_vec()));
                }
                _ => {}
            }
            i += len;
        }
        parsed
    }

    fn generate_empty_stage(
        defs: &ShaderDefinitions,
        props: &ShaderProperties,
        host: &HostCapabilities,
    ) -> ParsedSpirv {
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let main_fn = StructuredFunction::new(
            main_block,
            "main".to_owned(),
            AggregateType::VOID,
            vec![],
            vec![],
        );
        let mut info = StructuredProgramInfo::new();
        info.functions.push(main_fn);

        let usage = AttributeUsage::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: defs,
            properties: props,
            host_capabilities: host,
            target_api: TargetApi::Vulkan,
        };
        let bytes = generate(&mut info, &arena, &params);
        parse_spirv(&bytes)
    }

    fn assert_no_duplicate_block_decorations(parsed: &ParsedSpirv) {
        let mut seen_blocks: HashMap<Word, Vec<u32>> = HashMap::new();
        for &(target, dec, _) in &parsed.decorations {
            if dec == spirv::Decoration::Block as u32
                || dec == spirv::Decoration::BufferBlock as u32
            {
                seen_blocks.entry(target).or_default().push(dec);
            }
        }
        for (id, decs) in seen_blocks {
            assert_eq!(
                decs.len(),
                1,
                "ID %{id} received duplicate/conflicting Block/BufferBlock decorations: {decs:?}"
            );
        }
    }

    #[test]
    fn geometry_and_tessellation_per_vertex_structs_are_distinct_and_never_duplicate_block() {
        for (stage, gp_passthrough, with_xfb) in [
            (ShaderStage::Geometry, false, false),
            (ShaderStage::Geometry, true, true),
            (ShaderStage::TessellationControl, false, false),
            (ShaderStage::TessellationEvaluation, false, false),
        ] {
            let mut defs = ShaderDefinitions::graphics(
                stage,
                GpuGraphicsState::default(),
                gp_passthrough,
                1,
                OutputTopology::TriangleStrip,
                3,
            );
            if with_xfb {
                defs.last_in_vertex_pipeline = true;
                // Position lives at Maxwell attribute byte offset 0x70 (word 28, vec 7).
                let mut tf_outputs = vec![TransformFeedbackOutput::default(); 32];
                tf_outputs[28] = TransformFeedbackOutput::new(0, 0, 16);
                defs.set_transform_feedback(1u64 << 7, tf_outputs);
            }

            let props = ShaderProperties::new();
            let host = HostCapabilities {
                supports_geometry_shader_passthrough: gp_passthrough,
                ..HostCapabilities::default()
            };

            let parsed = generate_empty_stage(&defs, &props, &host);
            assert_no_duplicate_block_decorations(&parsed);

            // Identify all `gl_PerVertex` OpTypeStruct IDs.
            let per_vertex_structs: Vec<Word> = parsed
                .structs
                .keys()
                .copied()
                .filter(|id| parsed.names.get(id).map(String::as_str) == Some("gl_PerVertex"))
                .collect();
            assert_eq!(
                per_vertex_structs.len(),
                2,
                "stage {stage:?} (passthrough={gp_passthrough}) must emit 2 distinct gl_PerVertex OpTypeStruct IDs, got {per_vertex_structs:?}"
            );
            assert_ne!(per_vertex_structs[0], per_vertex_structs[1]);

            // Resolve the struct IDs referenced by input `gl_in` and output `gl_PerVertex`.
            let mut input_struct = None;
            let mut output_struct = None;
            for &(var_id, ptr_ty, storage) in &parsed.variables {
                let &(_, pointee) = parsed.pointers.get(&ptr_ty).expect("var pointer type");
                let struct_ty = parsed.arrays.get(&pointee).copied().unwrap_or(pointee);
                if !per_vertex_structs.contains(&struct_ty) {
                    continue;
                }
                if storage == spirv::StorageClass::Input as u32 {
                    assert_eq!(parsed.names.get(&var_id).map(String::as_str), Some("gl_in"));
                    input_struct = Some(struct_ty);
                } else if storage == spirv::StorageClass::Output as u32 {
                    output_struct = Some(struct_ty);
                }
            }
            let in_ty = input_struct.expect("input gl_in per-vertex struct");
            let out_ty = output_struct.expect("output gl_PerVertex struct");
            assert_ne!(
                in_ty, out_ty,
                "input gl_in and output gl_PerVertex must use distinct OpTypeStruct IDs"
            );

            // Each per-vertex struct must have exactly 1 Block decoration and 1 BuiltIn per member.
            for ty in [in_ty, out_ty] {
                let block_count = parsed
                    .decorations
                    .iter()
                    .filter(|&&(t, d, _)| t == ty && d == spirv::Decoration::Block as u32)
                    .count();
                assert_eq!(block_count, 1, "struct %{ty} must have exactly one Block");

                for member in 0..3u32 {
                    let builtin_count = parsed
                        .member_decorations
                        .iter()
                        .filter(|&&(t, m, d, _)| {
                            t == ty && m == member && d == spirv::Decoration::BuiltIn as u32
                        })
                        .count();
                    assert_eq!(
                        builtin_count, 1,
                        "struct %{ty} member {member} must have exactly one BuiltIn"
                    );
                }
            }

            // PassthroughNV must only decorate input `gl_in` and never leak onto output.
            let in_passthrough: Vec<u32> = parsed
                .member_decorations
                .iter()
                .filter(|&&(t, _, d, _)| t == in_ty && d == spirv::Decoration::PassthroughNV as u32)
                .map(|&(_, m, _, _)| m)
                .collect();
            let out_passthrough_count = parsed
                .member_decorations
                .iter()
                .filter(|&&(t, _, d, _)| {
                    t == out_ty && d == spirv::Decoration::PassthroughNV as u32
                })
                .count();
            assert_eq!(
                out_passthrough_count, 0,
                "PassthroughNV must never leak onto output gl_PerVertex"
            );
            if gp_passthrough {
                assert_eq!(in_passthrough, vec![0, 1, 2]);
            } else {
                assert_eq!(in_passthrough, Vec::<u32>::new());
            }

            // Transform feedback decorations must only decorate output and never leak onto input.
            let xfb_decs = [
                spirv::Decoration::XfbBuffer as u32,
                spirv::Decoration::XfbStride as u32,
                spirv::Decoration::Offset as u32,
            ];
            let in_xfb_count = parsed
                .member_decorations
                .iter()
                .filter(|&&(t, _, d, _)| t == in_ty && xfb_decs.contains(&d))
                .count();
            let out_xfb_count = parsed
                .member_decorations
                .iter()
                .filter(|&&(t, m, d, _)| t == out_ty && m == 0 && xfb_decs.contains(&d))
                .count();
            assert_eq!(
                in_xfb_count, 0,
                "XfbBuffer/XfbStride/Offset must never leak onto input gl_in"
            );
            if with_xfb {
                assert_eq!(out_xfb_count, 3);
            } else {
                assert_eq!(out_xfb_count, 0);
            }
        }
    }

    #[test]
    fn clip_distances_are_captured_from_any_component() {
        // Captured elements with their offsets, and the offset of the array.
        for (captured, expected) in [
            (vec![], None),
            (vec![(0, 16)], Some(16)),
            (vec![(0, 16), (1, 20), (2, 24)], Some(16)),
            (vec![(2, 24), (3, 28)], Some(16)),
            (vec![(5, 36)], Some(16)),
            // The array would begin before the buffer for the first one.
            (vec![(1, 0), (4, 32)], Some(16)),
            (vec![(2, 0)], None),
        ] {
            let mut defs = ShaderDefinitions::graphics(
                ShaderStage::Vertex,
                GpuGraphicsState::default(),
                false,
                1,
                OutputTopology::TriangleStrip,
                3,
            );
            let mut tf_outputs = vec![TransformFeedbackOutput::default(); 0xc0];
            let mut vec_map = 0u64;
            for &(element, offset) in &captured {
                // `gl_ClipDistance` begins at attribute byte offset 0x2c0.
                let word = 0x2c0 / 4 + element;
                tf_outputs[word] = TransformFeedbackOutput::new(1, offset, 64);
                vec_map |= 1 << (word / 4);
            }
            defs.set_transform_feedback(vec_map, tf_outputs);

            let host = HostCapabilities::default();
            let parsed = generate_empty_stage(&defs, &ShaderProperties::new(), &host);
            let decorations: Vec<(u32, u32, u32)> = parsed
                .member_decorations
                .iter()
                .filter(|(_, _, decoration, _)| *decoration != spirv::Decoration::BuiltIn as u32)
                .map(|(_, member, decoration, args)| (*member, *decoration, args[0]))
                .collect();
            let expected = expected.map_or(vec![], |offset| {
                vec![
                    (2, spirv::Decoration::XfbBuffer as u32, 1),
                    (2, spirv::Decoration::XfbStride as u32, 64),
                    (2, spirv::Decoration::Offset as u32, offset),
                ]
            });
            assert_eq!(decorations, expected, "{captured:?}");
        }
    }

    #[test]
    fn ubo_and_ssbo_with_identical_members_do_not_collide_decorations() {
        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let mut props = ShaderProperties::new();
        let shared_layout = StructureType::new(vec![StructureField::new(
            AggregateType::ARRAY | AggregateType::VECTOR4 | AggregateType::FP32,
            "data".to_owned(),
            4,
        )]);
        props.add_or_update_constant_buffer(BufferDefinition::new(
            BufferLayout::Std140,
            0,
            0,
            "ubo0".to_owned(),
            shared_layout.clone(),
        ));
        props.add_or_update_constant_buffer(BufferDefinition::new(
            BufferLayout::Std140,
            0,
            1,
            "ubo1".to_owned(),
            shared_layout.clone(),
        ));
        props.add_or_update_storage_buffer(BufferDefinition::new(
            BufferLayout::Std430,
            1,
            0,
            "ssbo0".to_owned(),
            shared_layout,
        ));

        let host = HostCapabilities::default();
        let parsed = generate_empty_stage(&defs, &props, &host);
        assert_no_duplicate_block_decorations(&parsed);

        let struct_for_var = |name: &str| -> Word {
            let &(var_id, ptr_ty, _) = parsed
                .variables
                .iter()
                .find(|&&(id, _, _)| parsed.names.get(&id).map(String::as_str) == Some(name))
                .expect("buffer variable");
            let _ = var_id;
            parsed.pointers[&ptr_ty].1
        };

        let ubo0_ty = struct_for_var("ubo0");
        let ubo1_ty = struct_for_var("ubo1");
        let ssbo0_ty = struct_for_var("ssbo0");
        assert_eq!(ubo0_ty, ubo1_ty, "identical UBOs should share one struct");
        assert_ne!(
            ubo0_ty, ssbo0_ty,
            "UBO (Block) and SSBO (BufferBlock) must use distinct struct IDs"
        );

        let array_strides: Vec<Word> = parsed
            .decorations
            .iter()
            .filter(|&&(_, d, _)| d == spirv::Decoration::ArrayStride as u32)
            .map(|&(t, _, _)| t)
            .collect();
        let unique_arrays: HashSet<Word> = array_strides.iter().copied().collect();
        assert_eq!(
            array_strides.len(),
            unique_arrays.len(),
            "ArrayStride must not be emitted twice for the same array type"
        );
    }
}
