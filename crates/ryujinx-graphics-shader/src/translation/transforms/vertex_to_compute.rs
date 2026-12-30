// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Vertex-to-compute transform.
//!
//! Rewrites vertex-shader I/O operations so the shader can run as compute.
//! Input loads become texture-buffer fetches or constant-buffer loads;
//! output loads/stores become local-memory accesses.

use crate::enums::{AttributeType, SamplerType, ShaderStage, TextureFormat};
use crate::gpu_accessor::GpuAccessor;
use crate::ir::{
    BasicBlock, Instruction, IoVariable, IrNode, Operand, Operation, StorageKind, TextureFlags,
    TextureOperation,
};
use crate::translation::emitter_context::local;
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::resource_reservations::ResourceReservations;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::target::TargetLanguage;

/// C# `VertexInfoBufferField` indices -- must match struct field order.
const VERTEX_COUNTS: i32 = 0;
#[allow(dead_code)]
const GEOMETRY_COUNTS: i32 = 1;
const VERTEX_STRIDES: i32 = 2;
const VERTEX_OFFSETS: i32 = 3;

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

/// Runs vertex-to-compute transform on one block.
///
/// Iterates operations, replacing vertex I/O with compute-friendly equivalents.
///
/// # Panics
///
/// Panics if an input-load operation has no destination, or if the
/// `IoVariable` discriminant is out of range.
#[allow(clippy::too_many_lines)]
pub fn run_pass(
    definitions: &ShaderDefinitions,
    resource_manager: &ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    block: &mut BasicBlock,
) {
    if definitions.stage != ShaderStage::Vertex {
        return;
    }

    let mut new_ops: Vec<IrNode> = Vec::with_capacity(block.operations.len());

    for node in block.operations.drain(..) {
        let IrNode::Op(ref operation) = node else {
            new_ops.push(node);
            continue;
        };

        if operation.inst == Instruction::LOAD && operation.storage_kind == StorageKind::Input {
            let dest = operation.dest().copied().unwrap();
            let io_var = IoVariable::from_i32(operation.source(0).value).unwrap();

            let replaced = match io_var {
                IoVariable::BaseInstance => {
                    generate_base_instance_load(resource_manager, &mut new_ops, dest);
                    true
                }
                IoVariable::BaseVertex => {
                    generate_base_vertex_load(resource_manager, &mut new_ops, dest);
                    true
                }
                IoVariable::InstanceId => {
                    generate_instance_id_load(&mut new_ops, dest);
                    true
                }
                IoVariable::InstanceIndex => {
                    generate_instance_index_load(resource_manager, &mut new_ops, dest);
                    true
                }
                IoVariable::VertexId | IoVariable::VertexIndex => {
                    generate_vertex_index_load(resource_manager, &mut new_ops, dest);
                    true
                }
                IoVariable::UserDefined => {
                    let location = operation.source(1).value;
                    let component = operation.source(2).value;
                    generate_user_defined_load(
                        definitions,
                        resource_manager,
                        &mut new_ops,
                        dest,
                        location,
                        component,
                    );
                    true
                }
                IoVariable::GlobalId
                | IoVariable::SubgroupEqMask
                | IoVariable::SubgroupGeMask
                | IoVariable::SubgroupGtMask
                | IoVariable::SubgroupLaneId
                | IoVariable::SubgroupLeMask
                | IoVariable::SubgroupLtMask => {
                    // Valid for vertex shaders running as compute.
                    false
                }
                _ => {
                    gpu_accessor.log(&format!("Invalid input \"{io_var:?}\"."));
                    false
                }
            };

            if replaced {
                // Drop original op (replaced by new_ops entries).
                continue;
            }
        } else if operation.inst == Instruction::LOAD
            && operation.storage_kind == StorageKind::Output
        {
            if let Some(output_offset) = try_get_output_offset(resource_manager, operation) {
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
            } else {
                let io_var = IoVariable::from_i32(operation.source(0).value).unwrap();
                gpu_accessor.log(&format!("Invalid output \"{io_var:?}\"."));
                if let Some(dest) = operation.dest().copied() {
                    new_ops.push(IrNode::Op(Operation::with_dest(
                        Instruction::COPY,
                        Some(dest),
                        vec![Operand::constant(0)],
                    )));
                }
            }
            continue;
        } else if operation.inst == Instruction::STORE
            && operation.storage_kind == StorageKind::Output
        {
            if let Some(output_offset) = try_get_output_offset(resource_manager, operation) {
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
            } else {
                let io_var = IoVariable::from_i32(operation.source(0).value).unwrap();
                gpu_accessor.log(&format!("Invalid output \"{io_var:?}\"."));
            }
            continue;
        }

        new_ops.push(node);
    }

    block.operations = new_ops;
}

// ---------------------------------------------------------------------------
// UserDefined attribute loading
// ---------------------------------------------------------------------------

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn generate_user_defined_load(
    definitions: &ShaderDefinitions,
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    dest: Operand,
    location: i32,
    component: i32,
) {
    let attr_type = definitions.get_attribute_type(location as usize);

    if attr_type.intersects(AttributeType::ANY_PACKED) {
        // Packed attribute -- sample all components via texture buffer.
        let needs_sext_norm = attr_type.contains(AttributeType::PACKED_RGB10A2_SIGNED);
        let reservations = resource_manager.reservations.as_ref().unwrap();
        let sb = reservations.get_vertex_buffer_texture_set_and_binding(location);

        let temp = if needs_sext_norm { local() } else { dest };
        let vertex_elem_offset = generate_vertex_offset(resource_manager, ops, location, 0);

        ops.push(IrNode::TextureOp(Box::new(TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_BUFFER,
            TextureFormat::Unknown,
            TextureFlags::INT_COORDS,
            sb.set_index,
            sb.binding,
            1 << component,
            vec![temp],
            vec![vertex_elem_offset],
        ))));

        if needs_sext_norm {
            let sint = attr_type.contains(AttributeType::SINT);
            let bits = if component == 3 { 2 } else { 10 };
            copy_sign_extended_normalized(ops, bits, !sint, dest, temp);
        }
    } else {
        // Non-packed -- one component per fetch.
        let reservations = resource_manager.reservations.as_ref().unwrap();
        let sb = reservations.get_vertex_buffer_texture_set_and_binding(location);

        let temp = if component > 0 { local() } else { dest };
        let vertex_elem_offset = generate_vertex_offset(resource_manager, ops, location, component);

        ops.push(IrNode::TextureOp(Box::new(TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_BUFFER,
            TextureFormat::Unknown,
            TextureFlags::INT_COORDS,
            sb.set_index,
            sb.binding,
            1,
            vec![temp],
            vec![vertex_elem_offset],
        ))));

        if component > 0 {
            copy_masked(resource_manager, ops, location, component, dest, temp);
        }
    }
}

// ---------------------------------------------------------------------------
// Vertex offset calculation
// ---------------------------------------------------------------------------

fn generate_vertex_offset(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    location: i32,
    component: i32,
) -> Operand {
    let reservations = resource_manager.reservations.as_ref().unwrap();
    let vi_cb = reservations.vertex_info_constant_buffer_binding;

    let vertex_rate_id = local();
    generate_vertex_id_vertex_rate_load(resource_manager, ops, vertex_rate_id);

    let instance_rate_id = local();
    generate_vertex_id_instance_rate_load(resource_manager, ops, instance_rate_id);

    // Load attribute offset.
    let attribute_offset = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::ConstantBuffer,
        Some(attribute_offset),
        vec![
            Operand::constant(vi_cb),
            Operand::constant(VERTEX_OFFSETS),
            Operand::constant(location),
            Operand::constant(0),
        ],
    )));

    // Load is-instance-rate flag.
    let is_instance_rate = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::ConstantBuffer,
        Some(is_instance_rate),
        vec![
            Operand::constant(vi_cb),
            Operand::constant(VERTEX_OFFSETS),
            Operand::constant(location),
            Operand::constant(1),
        ],
    )));

    // Select vertex or instance rate ID.
    let vertex_id = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::CONDITIONAL_SELECT,
        Some(vertex_id),
        vec![is_instance_rate, instance_rate_id, vertex_rate_id],
    )));

    // Load stride.
    let vertex_stride = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::ConstantBuffer,
        Some(vertex_stride),
        vec![
            Operand::constant(vi_cb),
            Operand::constant(VERTEX_STRIDES),
            Operand::constant(location),
            Operand::constant(0),
        ],
    )));

    // base_offset = vertex_id * stride.
    let vertex_base_offset = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::MULTIPLY,
        Some(vertex_base_offset),
        vec![vertex_id, vertex_stride],
    )));

    // offset = attribute_offset + base_offset.
    let vertex_offset = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(vertex_offset),
        vec![attribute_offset, vertex_base_offset],
    )));

    if component != 0 {
        let vertex_elem_offset = local();
        ops.push(IrNode::Op(Operation::with_dest(
            Instruction::ADD,
            Some(vertex_elem_offset),
            vec![vertex_offset, Operand::constant(component)],
        )));
        vertex_elem_offset
    } else {
        vertex_offset
    }
}

// ---------------------------------------------------------------------------
// Sign-extend + normalize for packed RGB10A2
// ---------------------------------------------------------------------------

fn copy_sign_extended_normalized(
    ops: &mut Vec<IrNode>,
    bits: i32,
    normalize: bool,
    dest: Operand,
    src: Operand,
) {
    let left_shifted = local();
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::SHIFT_LEFT,
        Some(left_shifted),
        vec![src, Operand::constant(32 - bits)],
    )));

    let right_shifted = if normalize { local() } else { dest };
    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::SHIFT_RIGHT_S32,
        Some(right_shifted),
        vec![left_shifted, Operand::constant(32 - bits)],
    )));

    if normalize {
        let as_float = local();
        ops.push(IrNode::Op(Operation::with_dest(
            Instruction::CONVERT_S32_TO_FP32,
            Some(as_float),
            vec![right_shifted],
        )));
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0_f32 / (1_i32 << (bits - 1)) as f32;
        ops.push(IrNode::Op(Operation::with_dest(
            Instruction::FP32 | Instruction::MULTIPLY,
            Some(dest),
            vec![as_float, Operand::const_f(scale)],
        )));
    }
}

// ---------------------------------------------------------------------------
// Masked component copy (non-packed attributes)
// ---------------------------------------------------------------------------

fn copy_masked(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    location: i32,
    component: i32,
    dest: Operand,
    src: Operand,
) {
    let reservations = resource_manager.reservations.as_ref().unwrap();
    let vi_cb = reservations.vertex_info_constant_buffer_binding;

    let component_exists = local();
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::ConstantBuffer,
        Some(component_exists),
        vec![
            Operand::constant(vi_cb),
            Operand::constant(VERTEX_STRIDES),
            Operand::constant(location),
            Operand::constant(component),
        ],
    )));

    let default_val = if component == 3 {
        Operand::const_f(1.0)
    } else {
        Operand::const_f(0.0)
    };

    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::CONDITIONAL_SELECT,
        Some(dest),
        vec![component_exists, src, default_val],
    )));
}

// ---------------------------------------------------------------------------
// Simple I/O variable loads
// ---------------------------------------------------------------------------

fn generate_base_vertex_load(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    dest: Operand,
) {
    let reservations = resource_manager.reservations.as_ref().unwrap();
    let vi_cb = reservations.vertex_info_constant_buffer_binding;

    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::ConstantBuffer,
        Some(dest),
        vec![
            Operand::constant(vi_cb),
            Operand::constant(VERTEX_COUNTS),
            Operand::constant(2),
        ],
    )));
}

fn generate_base_instance_load(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    dest: Operand,
) {
    let reservations = resource_manager.reservations.as_ref().unwrap();
    let vi_cb = reservations.vertex_info_constant_buffer_binding;

    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::ConstantBuffer,
        Some(dest),
        vec![
            Operand::constant(vi_cb),
            Operand::constant(VERTEX_COUNTS),
            Operand::constant(3),
        ],
    )));
}

fn generate_vertex_index_load(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    dest: Operand,
) {
    let base_vertex = local();
    let vertex_id = local();

    generate_base_vertex_load(resource_manager, ops, base_vertex);
    generate_vertex_id_vertex_rate_load(resource_manager, ops, vertex_id);

    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(dest),
        vec![base_vertex, vertex_id],
    )));
}

fn generate_instance_index_load(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    dest: Operand,
) {
    let base_instance = local();
    let instance_id = local();

    generate_base_instance_load(resource_manager, ops, base_instance);

    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::Input,
        Some(instance_id),
        vec![
            Operand::constant(IoVariable::GlobalId as i32),
            Operand::constant(1),
        ],
    )));

    ops.push(IrNode::Op(Operation::with_dest(
        Instruction::ADD,
        Some(dest),
        vec![base_instance, instance_id],
    )));
}

fn generate_vertex_id_vertex_rate_load(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    dest: Operand,
) {
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::LocalMemory,
        Some(dest),
        vec![Operand::constant(
            resource_manager.local_vertex_index_vertex_rate_memory_id,
        )],
    )));
}

fn generate_vertex_id_instance_rate_load(
    resource_manager: &ResourceManager,
    ops: &mut Vec<IrNode>,
    dest: Operand,
) {
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::LocalMemory,
        Some(dest),
        vec![Operand::constant(
            resource_manager.local_vertex_index_instance_rate_memory_id,
        )],
    )));
}

fn generate_instance_id_load(ops: &mut Vec<IrNode>, dest: Operand) {
    ops.push(IrNode::Op(Operation::with_storage(
        Instruction::LOAD,
        StorageKind::Input,
        Some(dest),
        vec![
            Operand::constant(IoVariable::GlobalId as i32),
            Operand::constant(1),
        ],
    )));
}

// ---------------------------------------------------------------------------
// Output offset resolution
// ---------------------------------------------------------------------------

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn try_get_output_offset(resource_manager: &ResourceManager, operation: &Operation) -> Option<i32> {
    let reservations = resource_manager.reservations.as_ref()?;
    let is_store = operation.inst == Instruction::STORE;
    let io_var = IoVariable::from_i32(operation.source(0).value)?;

    if io_var == IoVariable::UserDefined {
        let last_index = operation.sources_count() - if is_store { 2 } else { 1 };
        let location = operation.source(1).value;
        let component = operation.source(last_index).value;
        reservations.try_get_offset(StorageKind::Output, location, component)
    } else if ResourceReservations::is_vector_or_array_variable(io_var) {
        let component = operation
            .source(operation.sources_count() - if is_store { 2 } else { 1 })
            .value;
        reservations.try_get_offset_component(StorageKind::Output, io_var, component)
    } else {
        reservations.try_get_offset_simple(StorageKind::Output, io_var)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::run_pass;
    use crate::descriptors::SetBindingPair;
    use crate::enums::{OutputTopology, ShaderStage};
    use crate::gpu_accessor::GpuAccessor;
    use crate::ir::{BasicBlock, Instruction, IoVariable, IrNode, Operand, Operation, StorageKind};
    use crate::program::GpuGraphicsState;
    use crate::translation::emitter_context::local;
    use crate::translation::feature_flags::FeatureFlags;
    use crate::translation::io_usage::IoUsage;
    use crate::translation::resource_manager::ResourceManager;
    use crate::translation::resource_reservations::ResourceReservations;
    use crate::translation::shader_definitions::ShaderDefinitions;

    struct TestGpuAccessor;

    impl GpuAccessor for TestGpuAccessor {
        fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
            &[]
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }

        fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(3, 0)
        }

        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(1, index)
        }

        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(2, 0)
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            1
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            1
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            1
        }
    }

    #[test]
    fn unconsumed_output_store_and_load_are_safely_lowered() {
        let accessor = Arc::new(TestGpuAccessor);
        let reservations = ResourceReservations::with_io(
            accessor.as_ref(),
            false,
            true,
            None,
            IoUsage::new(FeatureFlags::NONE, 0, 0),
        );
        let accessor_dyn: Arc<dyn GpuAccessor> = Arc::clone(&accessor) as Arc<dyn GpuAccessor>;
        let mut rm = ResourceManager::new(ShaderStage::Vertex, accessor_dyn, Some(reservations));
        let defs = ShaderDefinitions::graphics(
            ShaderStage::Vertex,
            GpuGraphicsState::default(),
            false,
            1,
            OutputTopology::PointList,
            0,
        );
        rm.set_vertex_as_compute_local_memories(defs.stage, defs.input_topology());

        let load_dest = local();
        let mut block = BasicBlock::new();
        // Unconsumed UserDefined output location 5 (not in IoUsage) STORE -> dropped.
        block.operations.push(IrNode::Op(Operation::with_storage(
            Instruction::STORE,
            StorageKind::Output,
            None,
            vec![
                Operand::constant(IoVariable::UserDefined as i32),
                Operand::constant(5),
                Operand::constant(0),
                Operand::constant(42),
            ],
        )));
        // Unconsumed UserDefined output location 5 LOAD -> COPY 0 into dest.
        block.operations.push(IrNode::Op(Operation::with_storage(
            Instruction::LOAD,
            StorageKind::Output,
            Some(load_dest),
            vec![
                Operand::constant(IoVariable::UserDefined as i32),
                Operand::constant(5),
                Operand::constant(0),
            ],
        )));
        // Valid Position.x STORE -> lowered to LocalMemory STORE.
        block.operations.push(IrNode::Op(Operation::with_storage(
            Instruction::STORE,
            StorageKind::Output,
            None,
            vec![
                Operand::constant(IoVariable::Position as i32),
                Operand::constant(0),
                Operand::constant(7),
            ],
        )));

        run_pass(&defs, &rm, accessor.as_ref(), &mut block);

        assert!(
            block
                .operations
                .iter()
                .all(|n| !matches!(n, IrNode::Op(op) if op.storage_kind == StorageKind::Output)),
            "no StorageKind::Output ops may remain after vertex_to_compute"
        );
        assert_eq!(block.operations.len(), 2);
        let IrNode::Op(load_repl) = &block.operations[0] else {
            panic!("expected Op for lowered load");
        };
        assert_eq!(load_repl.inst, Instruction::COPY);
        assert_eq!(load_repl.dest().copied(), Some(load_dest));
        assert_eq!(*load_repl.source(0), Operand::constant(0));

        let IrNode::Op(pos_store) = &block.operations[1] else {
            panic!("expected Op for lowered position store");
        };
        assert_eq!(pos_store.inst, Instruction::STORE);
        assert_eq!(pos_store.storage_kind, StorageKind::LocalMemory);
    }
}
