// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bindless-to-array pass.
//!
//! Rewrites bindless texture handles to indexed array accesses.
//! For each `TextureOperation` with the `BINDLESS` flag, walk the handle's
//! definition chain (via block-local scan) to find the LDC pattern and
//! convert it to an array-indexed texture access.

use std::collections::HashMap;

use crate::enums::TextureHandleType;
use crate::gpu_accessor::GpuAccessor;
use crate::ir::{
    BasicBlock, Instruction, IrNode, Operand, OperandType, Operation, PhiNode, StorageKind,
    TextureFlags, TextureOperation,
};
use crate::texture_handle;
use crate::translation::emitter_context;
use crate::translation::optimizations::utils;
use crate::translation::resource_manager::ResourceManager;

/// NVN texture handle constant buffer index.
const NVN_TEXTURE_BUFFER_INDEX: i32 = 2;

/// Hardcoded array length for OpenGL path.
const HARDCODED_ARRAY_LENGTH_OGL: i32 = 4;

/// Minimum array length. 1 and 0 elements are not considered arrays.
pub const MINIMUM_ARRAY_LENGTH: i32 = 2;

/// Collected rewrite info for the Vulkan path.
struct VkRewrite {
    node_idx: usize,
    cbuf_slot: i32,
    handle_index: i32,
    length: i32,
    ldc_vec_index: Operand,
    ldc_elem_index: Operand,
}

/// Builds a map from `LocalVariable` id to `(block_index, op_index)` across
/// the entire shader CFG (mirroring C#'s `operand.AsgOp` links).
fn build_def_map(blocks: &[BasicBlock]) -> HashMap<i32, (usize, usize)> {
    let mut map = HashMap::new();
    for (blk_idx, block) in blocks.iter().enumerate() {
        for (idx, node) in block.operations.iter().enumerate() {
            if let Some(d) = node.dest() {
                if d.op_type == OperandType::LocalVariable {
                    map.insert(d.value, (blk_idx, idx));
                }
            }
        }
    }
    map
}

/// Looks up the defining [`Operation`] for a `LocalVariable` operand anywhere
/// in `blocks`.
fn find_def_op<'a>(
    blocks: &'a [BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
    operand: Operand,
) -> Option<&'a Operation> {
    if operand.op_type != OperandType::LocalVariable {
        return None;
    }
    let &(blk_idx, idx) = def_map.get(&operand.value)?;
    blocks[blk_idx].operations[idx].as_operation()
}

/// Returns `true` if `block` contains any bindless texture operation.
fn block_has_bindless(block: &BasicBlock) -> bool {
    block.operations.iter().any(|n| {
        n.as_texture_op()
            .is_some_and(|t| t.flags.contains(TextureFlags::BINDLESS))
    })
}

/// Runs the bindless-to-array lowering over `blocks[block_index]` for OpenGL.
pub fn run_pass_ogl(
    blocks: &mut [BasicBlock],
    block_index: usize,
    resource_manager: &mut ResourceManager,
) {
    if !block_has_bindless(&blocks[block_index]) {
        return;
    }
    let def_map = build_def_map(blocks);
    run_pass_ogl_with_maps(blocks, block_index, &def_map, resource_manager);
}

/// Runs the bindless-to-array lowering over `blocks[block_index]` for OpenGL
/// using a prebuilt global `def_map`. Returns `true` if `blocks[block_index]`
/// was modified (requiring a per-block `def_map` refresh).
pub(crate) fn run_pass_ogl_with_maps(
    blocks: &mut [BasicBlock],
    block_index: usize,
    def_map: &HashMap<i32, (usize, usize)>,
    resource_manager: &mut ResourceManager,
) -> bool {
    if !block_has_bindless(&blocks[block_index]) {
        return false;
    }

    // Collect rewrites: (tex_op_index, base_offset, index_source_var)
    let mut rewrites: Vec<(usize, i32, Operand)> = Vec::new();

    for (node_idx, node) in blocks[block_index].operations.iter().enumerate() {
        let IrNode::TextureOp(tex_op) = node else {
            continue;
        };
        if !tex_op.flags.contains(TextureFlags::BINDLESS) {
            continue;
        }
        let handle_src = tex_op.op.sources[0];
        let Some(handle_asg_op) = find_def_op(blocks, def_map, handle_src) else {
            continue;
        };

        if handle_asg_op.inst != Instruction::LOAD
            || handle_asg_op.storage_kind != StorageKind::ConstantBuffer
            || handle_asg_op.sources_count() != 4
        {
            continue;
        }

        let ldc_src0 = *handle_asg_op.source(0);
        let Some(src0_cbuf_slot) = resource_manager.try_get_constant_buffer_slot(ldc_src0.value)
        else {
            continue;
        };
        if ldc_src0.op_type != OperandType::Constant || src0_cbuf_slot != NVN_TEXTURE_BUFFER_INDEX {
            continue;
        }

        let ldc_src1 = *handle_asg_op.source(1);
        if ldc_src1.op_type != OperandType::Constant || ldc_src1.value != 0 {
            continue;
        }

        let ldc_src2 = *handle_asg_op.source(2);

        // Walk: ldc_src2 -> ShiftRightU32 -> ShiftRightU32 -> Add
        let Some(shr_op) = find_def_op(blocks, def_map, ldc_src2) else {
            continue;
        };
        if shr_op.inst != Instruction::SHIFT_RIGHT_U32 {
            continue;
        }

        let Some(shr_op2) = find_def_op(blocks, def_map, *shr_op.source(0)) else {
            continue;
        };
        if shr_op2.inst != Instruction::SHIFT_RIGHT_U32 {
            continue;
        }

        let Some(add_op) = find_def_op(blocks, def_map, *shr_op2.source(0)) else {
            continue;
        };
        if add_op.inst != Instruction::ADD {
            continue;
        }

        let add_src1 = *add_op.source(1);
        if add_src1.op_type != OperandType::Constant {
            continue;
        }

        let base_offset = add_src1.value / 4;
        let source = *add_op.source(0);

        rewrites.push((node_idx, base_offset, source));
    }

    let block = &mut blocks[block_index];

    // Apply rewrites in reverse order to preserve indices.
    for (node_idx, base_offset, source) in rewrites.into_iter().rev() {
        // Turn into array first.
        if let IrNode::TextureOp(tex_op) = &mut block.operations[node_idx] {
            let pair = get_texture_or_image_binding(
                resource_manager,
                tex_op,
                NVN_TEXTURE_BUFFER_INDEX,
                base_offset,
                HARDCODED_ARRAY_LENGTH_OGL,
            );
            tex_op.turn_into_array(pair.set_index, pair.binding);

            // Insert ShiftRightU32 by 3 before the texture op.
            let index = emitter_context::local();
            let shr_by_3 = Operation::with_dest(
                Instruction::SHIFT_RIGHT_U32,
                Some(index),
                vec![source, Operand::constant(3)],
            );
            block.operations.insert(node_idx, IrNode::Op(shr_by_3));

            // Tex op moved to node_idx+1 now.
            if let IrNode::TextureOp(tex_op) = &mut block.operations[node_idx + 1] {
                tex_op.op.set_source(0, index);
            }
        }
    }
    true
}

/// Runs the bindless-to-array lowering over `blocks[block_index]` for Vulkan.
pub fn run_pass(
    blocks: &mut [BasicBlock],
    block_index: usize,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
) {
    if !block_has_bindless(&blocks[block_index]) {
        return;
    }
    let phi_nodes: Vec<PhiNode> = blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|n| match n {
            IrNode::Phi(p) => Some(p.clone()),
            _ => None,
        })
        .collect();
    let def_map = build_def_map(blocks);
    let _ = run_pass_with_maps(
        blocks,
        block_index,
        &phi_nodes,
        &def_map,
        resource_manager,
        gpu_accessor,
    );
}

/// Runs the bindless-to-array lowering over `blocks[block_index]` for Vulkan
/// using prebuilt global `phi_nodes` and `def_map`. Returns `true` if
/// `blocks[block_index]` was modified.
pub(crate) fn run_pass_with_maps(
    blocks: &mut [BasicBlock],
    block_index: usize,
    phi_nodes: &[PhiNode],
    def_map: &HashMap<i32, (usize, usize)>,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
) -> bool {
    if !block_has_bindless(&blocks[block_index]) {
        return false;
    }
    let rewrites = collect_vk_rewrites(
        blocks,
        block_index,
        phi_nodes,
        def_map,
        resource_manager,
        gpu_accessor,
    );
    if rewrites.is_empty() {
        return false;
    }
    apply_vk_rewrites(&mut blocks[block_index], resource_manager, rewrites);
    true
}

/// Scans for Vulkan bindless rewrite candidates.
#[allow(clippy::too_many_lines)]
fn collect_vk_rewrites(
    blocks: &[BasicBlock],
    block_index: usize,
    phi_nodes: &[PhiNode],
    def_map: &HashMap<i32, (usize, usize)>,
    resource_manager: &ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
) -> Vec<VkRewrite> {
    let mut rewrites: Vec<VkRewrite> = Vec::new();

    for (node_idx, node) in blocks[block_index].operations.iter().enumerate() {
        let IrNode::TextureOp(tex_op) = node else {
            continue;
        };
        if !tex_op.flags.contains(TextureFlags::BINDLESS) {
            continue;
        }

        let bindless_handle =
            utils::find_last_operation(tex_op.op.sources[0], blocks, block_index, phi_nodes, true);

        // Try to resolve through the def chain.
        let Some(mut handle_asg_op) = find_def_op(blocks, def_map, bindless_handle) else {
            continue;
        };

        let mut secondary_cbuf_slot = 0;
        let mut secondary_cbuf_offset = 0;
        let mut has_secondary_handle = false;

        // Check for BitwiseOr pattern (separate sampler handle).
        if handle_asg_op.inst == Instruction::BITWISE_OR {
            let src0 = utils::find_last_operation(
                *handle_asg_op.source(0),
                blocks,
                block_index,
                phi_nodes,
                true,
            );
            let src1 = utils::find_last_operation(
                *handle_asg_op.source(1),
                blocks,
                block_index,
                phi_nodes,
                true,
            );

            if src0.op_type == OperandType::ConstantBuffer
                && find_def_op(blocks, def_map, src1).is_some()
            {
                handle_asg_op = find_def_op(blocks, def_map, src1).unwrap();
                secondary_cbuf_slot = src0.cbuf_slot();
                secondary_cbuf_offset = src0.cbuf_offset();
                has_secondary_handle = true;
            } else if find_def_op(blocks, def_map, src0).is_some()
                && src1.op_type == OperandType::ConstantBuffer
            {
                handle_asg_op = find_def_op(blocks, def_map, src0).unwrap();
                secondary_cbuf_slot = src1.cbuf_slot();
                secondary_cbuf_offset = src1.cbuf_offset();
                has_secondary_handle = true;
            } else {
                continue;
            }
        }

        if let Some(rw) = try_build_vk_rewrite(
            resource_manager,
            gpu_accessor,
            handle_asg_op,
            node_idx,
            secondary_cbuf_slot,
            secondary_cbuf_offset,
            has_secondary_handle,
        ) {
            rewrites.push(rw);
        }
    }

    rewrites
}

/// Tries to build a Vulkan rewrite from a validated handle-assign operation.
#[allow(clippy::too_many_arguments)]
fn try_build_vk_rewrite(
    resource_manager: &ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    handle_asg_op: &Operation,
    node_idx: usize,
    secondary_cbuf_slot: i32,
    secondary_cbuf_offset: i32,
    has_secondary_handle: bool,
) -> Option<VkRewrite> {
    if handle_asg_op.inst != Instruction::LOAD
        || handle_asg_op.storage_kind != StorageKind::ConstantBuffer
        || handle_asg_op.sources_count() != 4
    {
        return None;
    }

    let ldc_src0 = *handle_asg_op.source(0);
    if ldc_src0.op_type != OperandType::Constant {
        return None;
    }
    let src0_cbuf_slot = resource_manager.try_get_constant_buffer_slot(ldc_src0.value)?;

    let ldc_src1 = *handle_asg_op.source(1);
    if ldc_src1.op_type != OperandType::Constant || ldc_src1.value != 0 {
        return None;
    }

    let ldc_vec_index = *handle_asg_op.source(2);
    let ldc_elem_index = *handle_asg_op.source(3);

    if ldc_vec_index.op_type != OperandType::LocalVariable
        || ldc_elem_index.op_type != OperandType::LocalVariable
    {
        return None;
    }

    let (cbuf_slot, handle_index) = if has_secondary_handle {
        (
            texture_handle::pack_slots(src0_cbuf_slot, secondary_cbuf_slot),
            texture_handle::pack_offsets(
                0,
                secondary_cbuf_offset,
                TextureHandleType::SeparateSamplerHandle,
            ),
        )
    } else {
        (src0_cbuf_slot, 0)
    };

    let length = MINIMUM_ARRAY_LENGTH
        .max(gpu_accessor.query_texture_array_length_from_buffer(src0_cbuf_slot));

    Some(VkRewrite {
        node_idx,
        cbuf_slot,
        handle_index,
        length,
        ldc_vec_index,
        ldc_elem_index,
    })
}

/// Applies collected Vulkan rewrites to the block.
fn apply_vk_rewrites(
    block: &mut BasicBlock,
    resource_manager: &mut ResourceManager,
    rewrites: Vec<VkRewrite>,
) {
    // Apply rewrites in reverse order.
    for rw in rewrites.into_iter().rev() {
        if let IrNode::TextureOp(tex_op) = &mut block.operations[rw.node_idx] {
            let pair = get_texture_or_image_binding(
                resource_manager,
                tex_op,
                rw.cbuf_slot,
                rw.handle_index,
                rw.length,
            );
            tex_op.turn_into_array(pair.set_index, pair.binding);
        }

        let vec_index = emitter_context::local();
        let elem_index = emitter_context::local();
        let index = emitter_context::local();
        let index_min = emitter_context::local();

        let ops = [
            IrNode::Op(Operation::with_dest(
                Instruction::SHIFT_LEFT,
                Some(vec_index),
                vec![rw.ldc_vec_index, Operand::constant(1)],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::SHIFT_RIGHT_U32,
                Some(elem_index),
                vec![rw.ldc_elem_index, Operand::constant(1)],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::ADD,
                Some(index),
                vec![vec_index, elem_index],
            )),
            IrNode::Op(Operation::with_dest(
                Instruction::MINIMUM_U32,
                Some(index_min),
                vec![index, Operand::constant(rw.length - 1)],
            )),
        ];

        // Insert ops before the texture op.
        for (i, op) in ops.into_iter().enumerate() {
            block.operations.insert(rw.node_idx + i, op);
        }

        // Tex op now at rw.node_idx + 4.
        if let IrNode::TextureOp(tex_op) = &mut block.operations[rw.node_idx + 4] {
            tex_op.op.set_source(0, index_min);
        }
    }
}

/// Helper: call `resource_manager.get_texture_or_image_binding` with the
/// texture op's metadata.
fn get_texture_or_image_binding(
    resource_manager: &mut ResourceManager,
    tex_op: &TextureOperation,
    cbuf_slot: i32,
    handle_index: i32,
    length: i32,
) -> crate::descriptors::SetBindingPair {
    resource_manager.get_texture_or_image_binding(
        tex_op.op.inst,
        tex_op.sampler_type,
        tex_op.format,
        tex_op.flags & !TextureFlags::BINDLESS,
        cbuf_slot,
        handle_index,
        length,
        false,
    )
}
