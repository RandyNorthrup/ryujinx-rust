// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Geometry-to-compute transform.
//!
//! Rewrites geometry-shader I/O operations (emit vertex, end primitive,
//! input/output loads and stores) so the shader can run as a compute shader.

use crate::enums::ShaderStage;
use crate::gpu_accessor::GpuAccessor;
use crate::ir::{BasicBlock, Instruction, IoVariable, IrNode, Operand, Operation, StorageKind};
use crate::translation::emitter_context::local;
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::resource_reservations::ResourceReservations;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::target::TargetLanguage;

/// C# `VertexInfoBufferField` indices -- must match struct field order.
const VERTEX_COUNTS: i32 = 0;

/// Returns `true` if this pass should run.
#[must_use]
pub fn is_enabled(
    _gpu_accessor: &dyn GpuAccessor,
    _stage: ShaderStage,
    _target_language: TargetLanguage,
    used_features: FeatureFlags,
) -> bool {
    used_features.contains(FeatureFlags::VTG_AS_COMPUTE)
}

/// Runs geometry-to-compute transform on one block.
///
/// Replaces geometry I/O ops with compute-friendly storage/local-memory ops.
///
/// # Panics
///
/// Panics if `IoVariable` discriminant is out of range.
#[allow(clippy::too_many_lines)]
pub fn run_pass(
    definitions: &ShaderDefinitions,
    resource_manager: &ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    block: &mut BasicBlock,
) {
    if definitions.stage != ShaderStage::Geometry {
        return;
    }

    let mut new_ops: Vec<IrNode> = Vec::with_capacity(block.operations.len());

    for node in block.operations.drain(..) {
        let IrNode::Op(ref operation) = node else {
            new_ops.push(node);
            continue;
        };

        let mut replaced = false;

        match operation.inst {
            Instruction::EMIT_VERTEX => {
                generate_emit_vertex(definitions, resource_manager, &mut new_ops);
                replaced = true;
            }
            Instruction::END_PRIMITIVE => {
                generate_end_primitive(definitions, resource_manager, &mut new_ops);
                replaced = true;
            }
            Instruction::LOAD if operation.storage_kind == StorageKind::Input => {
                let io_var = IoVariable::from_i32(operation.source(0).value).unwrap();

                if let Some(input_offset) =
                    try_get_offset(resource_manager, operation, StorageKind::Input)
                {
                    let prim_vertex = if io_var == IoVariable::UserDefined {
                        *operation.source(2)
                    } else {
                        *operation.source(1)
                    };

                    let vertex_elem_offset = generate_vertex_offset(
                        resource_manager,
                        &mut new_ops,
                        input_offset,
                        prim_vertex,
                    );

                    let reservations = resource_manager.reservations.as_ref().unwrap();
                    let dest = operation.dest().copied();
                    new_ops.push(IrNode::Op(Operation::with_storage(
                        Instruction::LOAD,
                        StorageKind::StorageBuffer,
                        dest,
                        vec![
                            Operand::constant(reservations.vertex_output_storage_buffer_binding),
                            Operand::constant(0),
                            vertex_elem_offset,
                        ],
                    )));
                    replaced = true;
                } else {
                    match io_var {
                        IoVariable::InvocationId => {
                            let dest = operation.dest().copied().unwrap();
                            generate_invocation_id(&mut new_ops, dest);
                            replaced = true;
                        }
                        IoVariable::PrimitiveId => {
                            let dest = operation.dest().copied().unwrap();
                            generate_primitive_id(resource_manager, &mut new_ops, dest);
                            replaced = true;
                        }
                        IoVariable::GlobalId
                        | IoVariable::SubgroupEqMask
                        | IoVariable::SubgroupGeMask
                        | IoVariable::SubgroupGtMask
                        | IoVariable::SubgroupLaneId
                        | IoVariable::SubgroupLeMask
                        | IoVariable::SubgroupLtMask => {
                            // Valid or expected for geometry shaders as compute.
                        }
                        _ => {
                            gpu_accessor.log(&format!("Invalid input \"{io_var:?}\"."));
                        }
                    }
                }
            }
            Instruction::LOAD if operation.storage_kind == StorageKind::Output => {
                if let Some(output_offset) =
                    try_get_offset(resource_manager, operation, StorageKind::Output)
                {
                    let dest = operation.dest().copied();
                    new_ops.push(IrNode::Op(Operation::with_storage(
                        Instruction::LOAD,
                        StorageKind::LocalMemory,
                        dest,
                        vec![
                            Operand::constant(resource_manager.local_vertex_data_memory_id),
                            Operand::constant(output_offset),
                        ],
                    )));
                    replaced = true;
                } else {
                    let io_var = IoVariable::from_i32(operation.source(0).value).unwrap();
                    gpu_accessor.log(&format!("Invalid output \"{io_var:?}\"."));
                }
            }
            Instruction::STORE if operation.storage_kind == StorageKind::Output => {
                if let Some(output_offset) =
                    try_get_offset(resource_manager, operation, StorageKind::Output)
                {
                    let value = *operation.source(operation.sources_count() - 1);
                    new_ops.push(IrNode::Op(Operation::with_storage(
                        Instruction::STORE,
                        StorageKind::LocalMemory,
                        None,
                        vec![
                            Operand::constant(resource_manager.local_vertex_data_memory_id),
                            Operand::constant(output_offset),
                            value,
                        ],
                    )));
                    replaced = true;
                } else {
                    let io_var = IoVariable::from_i32(operation.source(0).value).unwrap();
                    gpu_accessor.log(&format!("Invalid output \"{io_var:?}\"."));
                }
            }
            _ => {}
        }

        if !replaced {
            new_ops.push(node);
        }
    }

    block.operations = new_ops;
}

// ---------------------------------------------------------------------------
// Emit vertex / end primitive
// ---------------------------------------------------------------------------

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn generate_emit_vertex(
    definitions: &ShaderDefinitions,
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
) {
    let reservations = resource_manager.reservations.as_ref().unwrap();
    let vb_output_binding = reservations.geometry_vertex_output_storage_buffer_binding;
    let ib_output_binding = reservations.geometry_index_output_storage_buffer_binding;
    let stride = reservations.output_size_per_invocation;

    let output_prim_vertex = increment_local_memory(
        ops,
        resource_manager.local_geometry_output_vertex_count_memory_id,
    );

    let base_vertex_offset = generate_base_offset(
        resource_manager,
        ops,
        definitions.max_output_vertices * definitions.threads_per_input_primitive,
        definitions.threads_per_input_primitive,
    );

    let output_base_vertex = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(output_base_vertex),
        vec![base_vertex_offset, output_prim_vertex],
    )));

    let output_prim_index = increment_local_memory(
        ops,
        resource_manager.local_geometry_output_index_count_memory_id,
    );

    let base_index_offset = generate_base_offset(
        resource_manager,
        ops,
        definitions.get_geometry_output_index_buffer_stride(),
        definitions.threads_per_input_primitive,
    );

    let output_base_index = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(output_base_index),
        vec![base_index_offset, output_prim_index],
    )));

    // Store index → vertex mapping.
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::STORE,
        StorageKind::StorageBuffer,
        None,
        vec![
            Operand::constant(ib_output_binding),
            Operand::constant(0),
            output_base_index,
            output_base_vertex,
        ],
    )));

    let base_offset = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::MULTIPLY,
        Some(base_offset),
        vec![output_base_vertex, Operand::constant(stride)],
    )));

    // Copy all local-vertex-data slots to storage buffer.
    for offset in 0..stride {
        let vertex_offset = if offset > 0 {
            let vo = local();
            ops.push(IrNode::Op(Operation::with_dest(
                Instruction::ADD,
                Some(vo),
                vec![base_offset, Operand::constant(offset)],
            )));
            vo
        } else {
            base_offset
        };

        let value = local();
        ops.push(IrNode::Op(Operation::with_storage(
            Instruction::LOAD,
            StorageKind::LocalMemory,
            Some(value),
            vec![
                Operand::constant(resource_manager.local_vertex_data_memory_id),
                Operand::constant(offset),
            ],
        )));

        ops.push(IrNode::Op(Operation::with_storage(
            Instruction::STORE,
            StorageKind::StorageBuffer,
            None,
            vec![
                Operand::constant(vb_output_binding),
                Operand::constant(0),
                vertex_offset,
                value,
            ],
        )));
    }
}

fn generate_end_primitive(
    definitions: &ShaderDefinitions,
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
) {
    let reservations = resource_manager.reservations.as_ref().unwrap();
    let ib_output_binding = reservations.geometry_index_output_storage_buffer_binding;

    let output_prim_index = increment_local_memory(
        ops,
        resource_manager.local_geometry_output_index_count_memory_id,
    );

    let base_index_offset = generate_base_offset(
        resource_manager,
        ops,
        definitions.get_geometry_output_index_buffer_stride(),
        definitions.threads_per_input_primitive,
    );

    let output_base_index = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(output_base_index),
        vec![base_index_offset, output_prim_index],
    )));

    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::STORE,
        StorageKind::StorageBuffer,
        None,
        vec![
            Operand::constant(ib_output_binding),
            Operand::constant(0),
            output_base_index,
            Operand::constant(-1),
        ],
    )));
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn generate_base_offset(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    stride: i32,
    threads_per_input_primitive: i32,
) -> Operand {
    let primitive_id = local();
    generate_primitive_id(resource_manager, ops, primitive_id);

    let base_offset = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::MULTIPLY,
        Some(base_offset),
        vec![primitive_id, Operand::constant(stride)],
    )));

    let invocation_id = local();
    generate_invocation_id(ops, invocation_id);

    let invocation_offset = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::MULTIPLY,
        Some(invocation_offset),
        vec![
            invocation_id,
            Operand::constant(stride / threads_per_input_primitive),
        ],
    )));

    let combined_offset = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(combined_offset),
        vec![base_offset, invocation_offset],
    )));

    combined_offset
}

fn increment_local_memory(ops: &mut Vec<IrNode>, memory_id: i32) -> Operand {
    let old_value = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::LocalMemory,
        Some(old_value),
        vec![Operand::constant(memory_id)],
    )));

    let new_value = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(new_value),
        vec![old_value, Operand::constant(1)],
    )));

    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::STORE,
        StorageKind::LocalMemory,
        None,
        vec![Operand::constant(memory_id), new_value],
    )));

    old_value
}

fn generate_vertex_offset(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    element_offset: i32,
    prim_vertex: Operand,
) -> Operand {
    let reservations = resource_manager.reservations.as_ref().unwrap();
    let vertex_info_cb_binding = reservations.vertex_info_constant_buffer_binding;

    let vertex_count = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::ConstantBuffer,
        Some(vertex_count),
        vec![
            Operand::constant(vertex_info_cb_binding),
            Operand::constant(VERTEX_COUNTS),
            Operand::constant(0),
        ],
    )));

    let prim_input_vertex = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::LocalMemory,
        Some(prim_input_vertex),
        vec![
            Operand::constant(resource_manager.local_topology_remap_memory_id),
            prim_vertex,
        ],
    )));

    let instance_index = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::Input,
        Some(instance_index),
        vec![
            Operand::constant(IoVariable::GlobalId as i32),
            Operand::constant(1),
        ],
    )));

    let base_vertex = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::MULTIPLY,
        Some(base_vertex),
        vec![instance_index, vertex_count],
    )));

    let vertex_index = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(vertex_index),
        vec![base_vertex, prim_input_vertex],
    )));

    let vertex_base_offset = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::MULTIPLY,
        Some(vertex_base_offset),
        vec![
            vertex_index,
            Operand::constant(reservations.input_size_per_invocation),
        ],
    )));

    if element_offset != 0 {
        let vertex_elem_offset = local();
        ops.push(IrNode::Op(Operation::with_dest(
            Instruction::ADD,
            Some(vertex_elem_offset),
            vec![vertex_base_offset, Operand::constant(element_offset)],
        )));
        vertex_elem_offset
    } else {
        vertex_base_offset
    }
}

fn generate_primitive_id(resource_manager: &ResourceManager, ops: &mut Vec<IrNode>, dest: Operand) {
    let reservations = resource_manager.reservations.as_ref().unwrap();
    let vertex_info_cb_binding = reservations.vertex_info_constant_buffer_binding;

    let vertex_count = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::ConstantBuffer,
        Some(vertex_count),
        vec![
            Operand::constant(vertex_info_cb_binding),
            Operand::constant(VERTEX_COUNTS),
            Operand::constant(0),
        ],
    )));

    let vertex_index = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::Input,
        Some(vertex_index),
        vec![
            Operand::constant(IoVariable::GlobalId as i32),
            Operand::constant(0),
        ],
    )));

    let instance_index = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::Input,
        Some(instance_index),
        vec![
            Operand::constant(IoVariable::GlobalId as i32),
            Operand::constant(1),
        ],
    )));

    let base_vertex = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::MULTIPLY,
        Some(base_vertex),
        vec![instance_index, vertex_count],
    )));

    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(dest),
        vec![base_vertex, vertex_index],
    )));
}

fn generate_invocation_id(ops: &mut Vec<IrNode>, dest: Operand) {
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::Input,
        Some(dest),
        vec![
            Operand::constant(IoVariable::GlobalId as i32),
            Operand::constant(2),
        ],
    )));
}

// ---------------------------------------------------------------------------
// Offset resolution
// ---------------------------------------------------------------------------

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn try_get_offset(
    resource_manager: &ResourceManager,
    operation: &Operation,
    storage_kind: StorageKind,
) -> Option<i32> {
    let reservations = resource_manager.reservations.as_ref()?;
    let is_store = operation.inst == Instruction::STORE;
    let io_var = IoVariable::from_i32(operation.source(0).value)?;

    if io_var == IoVariable::UserDefined {
        let last_index = operation.sources_count() - if is_store { 2 } else { 1 };
        let location = operation.source(1).value;
        let component = operation.source(last_index).value;
        reservations.try_get_offset(storage_kind, location, component)
    } else if ResourceReservations::is_vector_or_array_variable(io_var) {
        let component = operation
            .source(operation.sources_count() - if is_store { 2 } else { 1 })
            .value;
        reservations.try_get_offset_component(storage_kind, io_var, component)
    } else {
        reservations.try_get_offset_simple(storage_kind, io_var)
    }
}
