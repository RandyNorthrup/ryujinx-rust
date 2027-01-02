// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bindless elimination pass.
//!
//! Rewrites texture operations that reference bindless handles to use
//! concrete descriptor bindings. Recognises patterns produced by the
//! compiler for separate texture and sampler handles:
//!
//! - Direct constant-buffer handle.
//! - `BitwiseOr` of two constant-buffer handles (masked, shifted or
//!   constant patterns).
//! - Handles that are computed from memory that is constant for the draw.
//! - Pool-based bindless access with separate texture/sampler indices.

use std::collections::HashMap;

use crate::enums::{SamplerType, TextureHandleType};
use crate::gpu_accessor::GpuAccessor;
use crate::ir::{
    BasicBlock, Instruction, IrNode, Operand, OperandType, Operation, PhiNode, StorageKind,
    TextureFlags,
};
use crate::structured_ir::shader_properties::ShaderProperties;
use crate::texture_handle;
use crate::translation::emitter_context;
use crate::translation::handle_expr::HandleExpr;
use crate::translation::optimizations::def_index::{MappedDefs, phi_def};
use crate::translation::optimizations::{bindless_to_array, utils};
use crate::translation::resource_manager::ResourceManager;

/// Whether 1D textures are sampled as 2D (matches `SAMPLE_1D_AS_2D` in
/// `inst_emit_texture`).
const SAMPLE_1D_AS_2D: bool = true;

/// Runs the bindless-elimination pass over the block at `block_index`.
///
/// For each `TextureOperation` with the `BINDLESS` flag, attempts to
/// convert it to a bound access via `try_convert_bindless` or
/// `generate_bindless_access`. Falls back to zeroing destinations and
/// removing the operation.
///
/// # Panics
///
/// Panics if `block_index` is out of range or if a bindless texture
/// operation node is not actually a `TextureOp` variant.
pub fn run_pass(
    blocks: &mut [BasicBlock],
    block_index: usize,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
) {
    if !blocks[block_index].operations.iter().any(|n| {
        n.as_texture_op()
            .is_some_and(|t| t.flags.contains(TextureFlags::BINDLESS))
    }) {
        return;
    }
    // Index SSA definitions across ALL basic blocks (mirroring C#'s global
    // `operand.AsgOp` pointers), because bindless handles are often computed in
    // a dominating entry block and sampled inside a conditional successor block.
    let mut def_map = build_def_map(blocks);
    run_pass_with_maps(
        blocks,
        block_index,
        &mut def_map,
        resource_manager,
        gpu_accessor,
    );
}

/// Runs bindless elimination over `blocks[block_index]` reusing a prebuilt
/// global `def_map` (refreshing only `block_index` on edits).
pub(crate) fn run_pass_with_maps(
    blocks: &mut [BasicBlock],
    block_index: usize,
    def_map: &mut HashMap<i32, (usize, usize)>,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
) {
    if !blocks[block_index].operations.iter().any(|n| {
        n.as_texture_op()
            .is_some_and(|t| t.flags.contains(TextureFlags::BINDLESS))
    }) {
        return;
    }

    let mut i = 0;
    while i < blocks[block_index].operations.len() {
        let is_bindless = blocks[block_index].operations[i]
            .as_texture_op()
            .is_some_and(|t| t.flags.contains(TextureFlags::BINDLESS));

        if !is_bindless {
            i += 1;
            continue;
        }

        if try_convert_bindless(
            blocks,
            block_index,
            def_map,
            resource_manager,
            gpu_accessor,
            i,
        ) {
            i += 1;
            continue;
        }

        if try_convert_computed(
            blocks,
            block_index,
            def_map,
            resource_manager,
            gpu_accessor,
            i,
        ) {
            i += 1;
            continue;
        }

        if let Some(inserted) = generate_bindless_access(
            blocks,
            block_index,
            def_map,
            resource_manager,
            gpu_accessor,
            i,
        ) {
            update_def_map_block(def_map, blocks, block_index);
            i += inserted + 1;
            continue;
        }

        // Failed -- zero all destinations and remove the texture op.
        let (type_name, dests) = {
            let tex_op = blocks[block_index].operations[i].as_texture_op().unwrap();
            let name = if tex_op.op.inst.is_image() {
                tex_op
                    .sampler_type
                    .glsl_image_type_name(tex_op.format.component_type().into())
            } else {
                tex_op.sampler_type.glsl_texture_type_name()
            };
            let d: Vec<Operand> = tex_op.op.dests.clone();
            (name, d)
        };

        gpu_accessor.log(&format!(
            "Failed to find handle source for bindless access of type \"{type_name}\"."
        ));

        let n_dests = dests.len();
        for (j, dest) in dests.into_iter().enumerate() {
            blocks[block_index].operations.insert(
                i + j,
                IrNode::Op(Operation::new(
                    Instruction::COPY,
                    0,
                    vec![dest],
                    vec![Operand::constant(0)],
                )),
            );
        }

        // Remove the now-shifted texture op.
        blocks[block_index].operations.remove(i + n_dests);
        update_def_map_block(def_map, blocks, block_index);
        // Advance past the inserted copies.
        i += n_dests;
    }
}

/// Refreshes `def_map` entries for `blocks[block_index]` after in-block edits.
pub(crate) fn update_def_map_block(
    def_map: &mut HashMap<i32, (usize, usize)>,
    blocks: &[BasicBlock],
    block_index: usize,
) {
    for (op_idx, node) in blocks[block_index].operations.iter().enumerate() {
        if let Some(d) = node.dest() {
            if d.op_type == OperandType::LocalVariable {
                def_map.insert(d.value, (block_index, op_idx));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Analysis helpers
// ---------------------------------------------------------------------------

/// Map `LocalVariable` id -> `(block_index, op_index)` of the defining node
/// across the entire shader CFG.
pub(crate) fn build_def_map(blocks: &[BasicBlock]) -> HashMap<i32, (usize, usize)> {
    let mut map = HashMap::new();
    for (blk_idx, block) in blocks.iter().enumerate() {
        for (op_idx, node) in block.operations.iter().enumerate() {
            if let Some(d) = node.dest() {
                if d.op_type == OperandType::LocalVariable {
                    map.insert(d.value, (blk_idx, op_idx));
                }
            }
        }
    }
    map
}

/// Returns the defining [`Operation`] for a `LocalVariable` operand anywhere in
/// `blocks`.
fn find_def_op<'a>(
    blocks: &'a [BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
    operand: Operand,
) -> Option<&'a Operation> {
    if operand.op_type != OperandType::LocalVariable {
        return None;
    }
    let &(blk_idx, op_idx) = def_map.get(&operand.value)?;
    blocks[blk_idx].operations[op_idx].as_operation()
}

/// Returns `true` when `operand` cannot possibly be a Maxwell integer bindless
/// texture/sampler handle (undefined value, uninitialized local, texture sample
/// output, or a floating-point computation left in a reused register on a
/// non-executing branch).
fn is_dead_non_handle_leaf(
    operand: Operand,
    blocks: &[BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
) -> bool {
    if operand.op_type == OperandType::Undefined {
        return true;
    }
    if operand.op_type != OperandType::LocalVariable {
        return false;
    }
    let Some(&(blk_idx, op_idx)) = def_map.get(&operand.value) else {
        return true;
    };
    match &blocks[blk_idx].operations[op_idx] {
        IrNode::TextureOp(_) => true,
        IrNode::Op(op) => op.inst.intersects(Instruction::FP32 | Instruction::FP64),
        IrNode::Phi(_) | IrNode::Comment(_) => false,
    }
}

/// Returns `true` when `operand` is a `LocalVariable` defined by either a
/// `PhiNode` or a branchless `CONDITIONAL_SELECT` (e.g. produced by
/// predicated if-conversion or deferred Ampere write commits).
fn is_phi_or_select(
    operand: Operand,
    blocks: &[BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
) -> bool {
    if operand.op_type != OperandType::LocalVariable {
        return false;
    }
    if find_phi_for_operand(operand, blocks, def_map).is_some() {
        return true;
    }
    find_def_op(blocks, def_map, operand).is_some_and(|op| {
        op.inst.opcode() == Instruction::CONDITIONAL_SELECT.opcode() && op.sources_count() >= 3
    })
}

/// See-through a phi node or `CONDITIONAL_SELECT` (recursively) where all
/// viable (non-dead) leaves are semantically the same `BitwiseOr` of two
/// constant-buffer operands.
fn try_get_operation<'a>(
    operand: Operand,
    blocks: &'a [BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
) -> Option<&'a Operation> {
    if is_phi_or_select(operand, blocks, def_map) {
        let mut leaves = Vec::new();
        let mut visited = Vec::new();
        collect_handle_leaves(operand, blocks, def_map, &mut visited, &mut leaves);
        leaves.retain(|&leaf| !is_dead_non_handle_leaf(leaf, blocks, def_map));
        let &first = leaves.first()?;
        for &leaf in &leaves[1..] {
            if !is_same_operand_deep(first, leaf, blocks, def_map) {
                return None;
            }
        }
        return find_def_op(blocks, def_map, first);
    }
    find_def_op(blocks, def_map, operand)
}

/// Flattens nested `PhiNode`, `CONDITIONAL_SELECT` (value arms `1` and `2`),
/// and `COPY` chains into their non-phi/non-select leaf operands (breaking
/// cycles via `visited`).
fn collect_handle_leaves(
    operand: Operand,
    blocks: &[BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
    visited: &mut Vec<i32>,
    out: &mut Vec<Operand>,
) {
    if operand.op_type == OperandType::LocalVariable {
        if let Some(phi) = find_phi_for_operand(operand, blocks, def_map) {
            if visited.contains(&operand.value) {
                return;
            }
            visited.push(operand.value);
            for idx in 0..phi.sources_count() {
                collect_handle_leaves(*phi.source(idx), blocks, def_map, visited, out);
            }
            return;
        }
        if let Some(op) = find_def_op(blocks, def_map, operand) {
            if op.inst == Instruction::COPY && op.sources_count() == 1 {
                if visited.contains(&operand.value) {
                    return;
                }
                visited.push(operand.value);
                collect_handle_leaves(*op.source(0), blocks, def_map, visited, out);
                return;
            }
            if op.inst.opcode() == Instruction::CONDITIONAL_SELECT.opcode()
                && op.sources_count() >= 3
            {
                if visited.contains(&operand.value) {
                    return;
                }
                visited.push(operand.value);
                collect_handle_leaves(*op.source(1), blocks, def_map, visited, out);
                collect_handle_leaves(*op.source(2), blocks, def_map, visited, out);
                return;
            }
        }
    }
    out.push(operand);
}

/// Deep operand comparison: for two `LocalVariable` operands, check whether
/// they are both defined by `BitwiseOr` of the same constant-buffer
/// sources.
fn is_same_operand_deep(
    x: Operand,
    y: Operand,
    blocks: &[BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
) -> bool {
    if x.op_type != OperandType::LocalVariable || y.op_type != OperandType::LocalVariable {
        return false;
    }
    let (Some(x_op), Some(y_op)) = (
        find_def_op(blocks, def_map, x),
        find_def_op(blocks, def_map, y),
    ) else {
        return false;
    };
    x_op.inst == Instruction::BITWISE_OR
        && y_op.inst == Instruction::BITWISE_OR
        && are_both_equal_constant_buffers(*x_op.source(0), *y_op.source(0))
        && are_both_equal_constant_buffers(*x_op.source(1), *y_op.source(1))
}

/// Returns `true` when both operands are `ConstantBuffer` with the same
/// value (slot + offset packed).
fn are_both_equal_constant_buffers(x: Operand, y: Operand) -> bool {
    x.op_type == OperandType::ConstantBuffer
        && y.op_type == OperandType::ConstantBuffer
        && x.value == y.value
}

/// Finds the phi node whose destination is `operand`.
fn find_phi_for_operand<'a>(
    operand: Operand,
    blocks: &'a [BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
) -> Option<&'a PhiNode> {
    if operand.op_type != OperandType::LocalVariable {
        return None;
    }
    let &(blk_idx, op_idx) = def_map.get(&operand.value)?;
    phi_def(&blocks[blk_idx].operations[op_idx], operand)
}

/// Resolves copies, selects and phi nodes as seen from block `block_index`.
fn find_last_operation(
    operand: Operand,
    blocks: &[BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
    block_index: usize,
) -> Operand {
    let defs = MappedDefs { blocks, def_map };
    utils::find_last_operation_indexed(operand, &defs, block_index, true)
}

/// For a `BitwiseAnd` operation, returns the constant-buffer source when the
/// other source matches the given `mask`.
#[allow(clippy::cast_sign_loss)]
fn get_source_for_masked_handle(
    op: &Operation,
    mask: u32,
    def_map: &HashMap<i32, (usize, usize)>,
    blocks: &[BasicBlock],
    block_index: usize,
) -> Option<Operand> {
    let raw0 = find_last_operation(*op.source(0), blocks, def_map, block_index);
    let raw1 = find_last_operation(*op.source(1), blocks, def_map, block_index);
    let src0 = resolve_operand(raw0, blocks, def_map);
    let src1 = resolve_operand(raw1, blocks, def_map);

    if src0.op_type == OperandType::ConstantBuffer && src1.op_type == OperandType::ConstantBuffer {
        return Some(if src0.cbuf_slot() == 1 { src1 } else { src0 });
    }
    if src0.op_type == OperandType::ConstantBuffer
        && src1.op_type == OperandType::Constant
        && src1.value as u32 == mask
    {
        return Some(src0);
    }
    if src0.op_type == OperandType::Constant
        && src1.op_type == OperandType::ConstantBuffer
        && src0.value as u32 == mask
    {
        return Some(src1);
    }
    None
}

/// Resolve an operand through `Copy` chains / trivial assignments.
fn resolve_operand(
    mut operand: Operand,
    blocks: &[BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
) -> Operand {
    for _ in 0..16 {
        if operand.op_type != OperandType::LocalVariable {
            break;
        }
        let Some(op) = find_def_op(blocks, def_map, operand) else {
            break;
        };
        if op.inst == Instruction::COPY && op.sources_count() == 1 {
            operand = *op.source(0);
        } else {
            break;
        }
    }
    operand
}

// ---------------------------------------------------------------------------
// TryConvertBindless
// ---------------------------------------------------------------------------

/// Attempts to convert a bindless texture access to a bound access by
/// recognising handle patterns from constant buffers.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn try_convert_bindless(
    blocks: &mut [BasicBlock],
    block_index: usize,
    def_map: &HashMap<i32, (usize, usize)>,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    op_index: usize,
) -> bool {
    let block = &blocks[block_index];
    let tex_op = block.operations[op_index].as_texture_op().unwrap();
    let inst = tex_op.op.inst;

    if inst == Instruction::TEXTURE_SAMPLE || inst.is_texture_query() {
        return try_convert_bindless_sample(
            blocks,
            block_index,
            def_map,
            resource_manager,
            gpu_accessor,
            op_index,
        );
    }

    if inst.is_image() {
        return try_convert_bindless_image(
            blocks,
            block_index,
            def_map,
            resource_manager,
            gpu_accessor,
            op_index,
        );
    }

    false
}

/// Handle the `TextureSample` / texture-query arm of `try_convert_bindless`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn try_convert_bindless_sample(
    blocks: &mut [BasicBlock],
    block_index: usize,
    def_map: &HashMap<i32, (usize, usize)>,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    op_index: usize,
) -> bool {
    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op()
        .unwrap();

    let mut bindless_handle = *tex_op.op.source(0);

    // See through Shuffle (used by some textureGrad implementations).
    if let Some(shuffle_op) = find_def_op(blocks, def_map, bindless_handle) {
        if shuffle_op.inst == Instruction::SHUFFLE {
            bindless_handle = *shuffle_op.source(0);
        }
    }

    // Resolve through phi nodes.
    bindless_handle = find_last_operation(bindless_handle, blocks, def_map, block_index);

    // If `bindless_handle` is still a phi or `CONDITIONAL_SELECT` whose only
    // viable (non-dead/non-FP) leaves are the same ConstantBuffer operand, see
    // through it directly.
    if is_phi_or_select(bindless_handle, blocks, def_map) {
        let mut leaves = Vec::new();
        let mut visited = Vec::new();
        collect_handle_leaves(bindless_handle, blocks, def_map, &mut visited, &mut leaves);
        leaves.retain(|&leaf| !is_dead_non_handle_leaf(leaf, blocks, def_map));
        if let Some(&first) = leaves.first() {
            if first.op_type == OperandType::ConstantBuffer
                && leaves
                    .iter()
                    .all(|&l| are_both_equal_constant_buffers(first, l))
            {
                bindless_handle = first;
            }
        }
    }

    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op()
        .unwrap();

    let rewrite_sampler_type = tex_op.sampler_type == SamplerType::TEXTURE_BUFFER
        || tex_op.op.inst == Instruction::TEXTURE_QUERY_SAMPLES
        || tex_op.op.inst == Instruction::TEXTURE_QUERY_SIZE;

    // Direct constant-buffer handle.
    if bindless_handle.op_type == OperandType::ConstantBuffer {
        set_handle(
            blocks,
            block_index,
            op_index,
            resource_manager,
            gpu_accessor,
            bindless_handle.cbuf_offset(),
            bindless_handle.cbuf_slot(),
            rewrite_sampler_type,
            false,
        );
        return true;
    }

    // BitwiseOr pattern.
    let Some(combine_op) = try_get_operation(bindless_handle, blocks, def_map) else {
        return false;
    };
    if combine_op.inst != Instruction::BITWISE_OR {
        return false;
    }

    let raw_src0 = *combine_op.source(0);
    let raw_src1 = *combine_op.source(1);

    // Resolve through phi nodes.
    let src0_resolved = find_last_operation(raw_src0, blocks, def_map, block_index);
    let src1_resolved = find_last_operation(raw_src1, blocks, def_map, block_index);

    // Canonicalise: constant always as src1.
    let (mut src0, mut src1) = if src0_resolved.op_type == OperandType::Constant
        && src1_resolved.op_type != OperandType::Constant
    {
        (src1_resolved, src0_resolved)
    } else {
        (src0_resolved, src1_resolved)
    };

    let mut handle_type = TextureHandleType::SeparateSamplerHandle;

    let src0_def = find_def_op(blocks, def_map, src0);
    let src1_def = find_def_op(blocks, def_map, src1);

    // Match C# BindlessElimination.TryConvertBindless patterns:
    // 1. Masked pattern: (tex & 0xFFFFF) | (samp & 0xFFF00000)
    // 2. Shifted pattern: (samp_id << 20) | tex   OR   tex | (samp_id << 20)
    // 3. Constant pattern: tex | const_sampler_handle
    if let Some((src0_op, src1_op)) = src0_def
        .zip(src1_def)
        .filter(|(a, b)| a.inst == Instruction::BITWISE_AND && b.inst == Instruction::BITWISE_AND)
    {
        let mut tex_src =
            get_source_for_masked_handle(src0_op, 0xF_FFFF, def_map, blocks, block_index);
        let mut samp_src =
            get_source_for_masked_handle(src1_op, 0xFFF0_0000, def_map, blocks, block_index);

        // OR is commutative -- try swapping.
        if tex_src.is_none() || samp_src.is_none() {
            tex_src = get_source_for_masked_handle(src1_op, 0xF_FFFF, def_map, blocks, block_index);
            samp_src =
                get_source_for_masked_handle(src0_op, 0xFFF0_0000, def_map, blocks, block_index);
        }

        let (Some(t), Some(s)) = (tex_src, samp_src) else {
            return false;
        };
        src0 = t;
        src1 = s;
    } else if let Some(shift_src) = src0_def
        .filter(|op0| op0.inst == Instruction::SHIFT_LEFT)
        .and_then(check_shift_left_20)
    {
        let shift_src = find_last_operation(shift_src, blocks, def_map, block_index);
        src0 = resolve_operand(src1, blocks, def_map);
        src1 = resolve_operand(shift_src, blocks, def_map);
        handle_type = TextureHandleType::SeparateSamplerId;
    } else if let Some(shift_src) = src1_def
        .filter(|op1| op1.inst == Instruction::SHIFT_LEFT)
        .and_then(check_shift_left_20)
    {
        let shift_src = find_last_operation(shift_src, blocks, def_map, block_index);
        src0 = resolve_operand(src0, blocks, def_map);
        src1 = resolve_operand(shift_src, blocks, def_map);
        handle_type = TextureHandleType::SeparateSamplerId;
    } else if src1.op_type == OperandType::Constant && src1.value.trailing_zeros() >= 20 {
        src0 = resolve_operand(src0, blocks, def_map);
        handle_type = TextureHandleType::SeparateConstantSamplerHandle;
    } else {
        src0 = resolve_operand(src0, blocks, def_map);
        src1 = resolve_operand(src1, blocks, def_map);
    }

    if src0.op_type != OperandType::ConstantBuffer {
        return false;
    }

    if handle_type == TextureHandleType::SeparateConstantSamplerHandle {
        set_handle(
            blocks,
            block_index,
            op_index,
            resource_manager,
            gpu_accessor,
            texture_handle::pack_offsets(
                src0.cbuf_offset(),
                (src1.value >> 20) & 0xfff,
                handle_type,
            ),
            texture_handle::pack_slots(src0.cbuf_slot(), 0),
            rewrite_sampler_type,
            false,
        );
        return true;
    }

    if src1.op_type == OperandType::ConstantBuffer {
        set_handle(
            blocks,
            block_index,
            op_index,
            resource_manager,
            gpu_accessor,
            texture_handle::pack_offsets(src0.cbuf_offset(), src1.cbuf_offset(), handle_type),
            texture_handle::pack_slots(src0.cbuf_slot(), src1.cbuf_slot()),
            rewrite_sampler_type,
            false,
        );
        return true;
    }

    false
}

/// Check if an operation is `ShiftLeft` by 20.
fn check_shift_left_20(op: &Operation) -> Option<Operand> {
    let shift = *op.source(1);
    if shift.op_type == OperandType::Constant && shift.value == 20 {
        Some(*op.source(0))
    } else {
        None
    }
}

/// Handle the image arm of `try_convert_bindless`.
#[allow(clippy::too_many_arguments)]
fn try_convert_bindless_image(
    blocks: &mut [BasicBlock],
    block_index: usize,
    def_map: &HashMap<i32, (usize, usize)>,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    op_index: usize,
) -> bool {
    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op()
        .unwrap();
    let handle_src = *tex_op.op.source(0);

    let mut src0 = find_last_operation(handle_src, blocks, def_map, block_index);

    if is_phi_or_select(src0, blocks, def_map) {
        let mut leaves = Vec::new();
        let mut visited = Vec::new();
        collect_handle_leaves(src0, blocks, def_map, &mut visited, &mut leaves);
        leaves.retain(|&leaf| !is_dead_non_handle_leaf(leaf, blocks, def_map));
        if let Some(&first) = leaves.first() {
            if first.op_type == OperandType::ConstantBuffer
                && leaves
                    .iter()
                    .all(|&l| are_both_equal_constant_buffers(first, l))
            {
                src0 = first;
            }
        }
    }

    if src0.op_type != OperandType::ConstantBuffer {
        return false;
    }

    let cbuf_offset = src0.cbuf_offset();
    let cbuf_slot = src0.cbuf_slot();

    // Determine format if unknown.
    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op_mut()
        .unwrap();
    if tex_op.format == crate::enums::TextureFormat::Unknown {
        if tex_op.op.inst == Instruction::IMAGE_ATOMIC {
            tex_op.format =
                ShaderProperties::get_texture_format_atomic(gpu_accessor, cbuf_offset, cbuf_slot);
        } else if tex_op.op.inst == Instruction::IMAGE_STORE {
            tex_op.format = ShaderProperties::get_texture_format_for_store(
                gpu_accessor,
                cbuf_offset,
                cbuf_slot,
            );
        } else {
            tex_op.format =
                ShaderProperties::get_texture_format(gpu_accessor, cbuf_offset, cbuf_slot);
        }
    }

    let rewrite_sampler_type = {
        let t = blocks[block_index].operations[op_index]
            .as_texture_op()
            .unwrap();
        t.sampler_type == SamplerType::TEXTURE_BUFFER
    };

    set_handle(
        blocks,
        block_index,
        op_index,
        resource_manager,
        gpu_accessor,
        cbuf_offset,
        cbuf_slot,
        rewrite_sampler_type,
        true,
    );

    true
}

// ---------------------------------------------------------------------------
// Computed handles
// ---------------------------------------------------------------------------

/// Uses a regular texture binding if the handle is constant for the whole draw,
/// even though the shader has to compute it.
///
/// The type of the texture is not known here, so this doesn't handle images, which
/// might need a format, and buffer textures, which might turn out not to be buffers.
fn try_convert_computed(
    blocks: &mut [BasicBlock],
    block_index: usize,
    def_map: &HashMap<i32, (usize, usize)>,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    op_index: usize,
) -> bool {
    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op()
        .unwrap();
    let inst = tex_op.op.inst;
    let sampler_type = tex_op.sampler_type;
    let flags = tex_op.flags & !TextureFlags::BINDLESS;
    let base_type = SamplerType::from_bits(sampler_type.bits() & SamplerType::MASK);
    if inst.is_image()
        || sampler_type == SamplerType::NONE
        || base_type == SamplerType::TEXTURE_BUFFER
    {
        return false;
    }

    let handle = *tex_op.op.source(0);
    let Some(expr) = HandleExpr::extract(handle, blocks, def_map, resource_manager, gpu_accessor)
    else {
        return false;
    };
    let Some(pair) =
        resource_manager.try_get_computed_texture_binding(inst, sampler_type, flags, expr)
    else {
        return false;
    };

    blocks[block_index].operations[op_index]
        .as_texture_op_mut()
        .unwrap()
        .set_binding(pair.set_index, pair.binding);
    true
}

// ---------------------------------------------------------------------------
// GenerateBindlessAccess
// ---------------------------------------------------------------------------

/// Generates pool-based bindless access with separate texture/sampler
/// indices. Returns `Some(n)` with the number of operations inserted before
/// `op_index` on success.
#[allow(clippy::too_many_arguments)]
fn generate_bindless_access(
    blocks: &mut [BasicBlock],
    block_index: usize,
    def_map: &HashMap<i32, (usize, usize)>,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    op_index: usize,
) -> Option<usize> {
    if !gpu_accessor.query_host_supports_separate_sampler() {
        return None;
    }

    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op()
        .unwrap();
    let bindless_handle = *tex_op.op.source(0);

    if !is_bindless_access_allowed(bindless_handle, blocks, def_map) {
        if !can_be_bindless_handle(bindless_handle, blocks, def_map) {
            return None;
        }
        // The indices are clamped to the pools, so that an unexpected value can not do
        // more harm than sampling the wrong texture.
        tracing::debug!(
            "Unrecognized handle source for bindless access by \"{:?}\", using the pools.",
            tex_op.op.inst
        );
    }

    let (new_ops, tex_pair, sampler_pair, texture_index_var) = build_bindless_ops(
        blocks,
        block_index,
        op_index,
        resource_manager,
        gpu_accessor,
        bindless_handle,
    );

    // Insert the new operations before op_index.
    let inserted = new_ops.len();
    for (j, op) in new_ops.into_iter().enumerate() {
        blocks[block_index].operations.insert(op_index + j, op);
    }

    // The texture op is now at op_index + inserted.
    let tex_op = blocks[block_index].operations[op_index + inserted]
        .as_texture_op_mut()
        .unwrap();

    tex_op.set_source(0, texture_index_var);

    if let Some((sp, sampler_index_var)) = sampler_pair {
        tex_op.insert_source(1, sampler_index_var);
        tex_op.turn_into_array_with_sampler(
            tex_pair.set_index,
            tex_pair.binding,
            sp.set_index,
            sp.binding,
        );
    } else {
        tex_op.turn_into_array(tex_pair.set_index, tex_pair.binding);
    }

    Some(inserted)
}

/// Builds the IR operations and binding pairs for a pool-based bindless
/// access.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build_bindless_ops(
    blocks: &[BasicBlock],
    block_index: usize,
    op_index: usize,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    bindless_handle: Operand,
) -> (
    Vec<IrNode>,
    crate::descriptors::SetBindingPair,
    Option<(crate::descriptors::SetBindingPair, Operand)>,
    Operand,
) {
    let texture_handle_var = emitter_context::local();
    let sampler_handle_var = emitter_context::local();
    let texture_index_var = emitter_context::local();

    let texture_pool_length = bindless_to_array::MINIMUM_ARRAY_LENGTH
        .max(gpu_accessor.query_texture_array_length_from_pool());

    let mut new_ops: Vec<IrNode> = vec![
        IrNode::Op(Operation::new(
            Instruction::BITWISE_AND,
            0,
            vec![texture_handle_var],
            vec![bindless_handle, Operand::constant(0xf_ffff)],
        )),
        IrNode::Op(Operation::new(
            Instruction::SHIFT_RIGHT_U32,
            0,
            vec![sampler_handle_var],
            vec![bindless_handle, Operand::constant(20)],
        )),
        IrNode::Op(Operation::new(
            Instruction::MINIMUM_U32,
            0,
            vec![texture_index_var],
            vec![
                texture_handle_var,
                Operand::constant(texture_pool_length - 1),
            ],
        )),
    ];

    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op()
        .unwrap();
    let tex_inst = tex_op.op.inst;
    let tex_type = tex_op.sampler_type;
    let tex_format = tex_op.format;
    let tex_flags = tex_op.flags & !TextureFlags::BINDLESS;
    let has_sampler = !tex_inst.is_image();

    let tex_pair = resource_manager.get_texture_or_image_binding(
        tex_inst,
        tex_type,
        tex_format,
        tex_flags,
        0,
        texture_handle::pack_offsets(0, 0, TextureHandleType::Direct),
        texture_pool_length,
        has_sampler,
    );

    let sampler_pair = if has_sampler {
        let sampler_index_var = emitter_context::local();
        let sampler_pool_length = bindless_to_array::MINIMUM_ARRAY_LENGTH
            .max(gpu_accessor.query_sampler_array_length_from_pool());

        new_ops.push(IrNode::Op(Operation::new(
            Instruction::MINIMUM_U32,
            0,
            vec![sampler_index_var],
            vec![
                sampler_handle_var,
                Operand::constant(sampler_pool_length - 1),
            ],
        )));

        let sp = resource_manager.get_texture_or_image_binding(
            tex_inst,
            SamplerType::NONE,
            tex_format,
            TextureFlags::NONE,
            0,
            texture_handle::pack_offsets(0, 0, TextureHandleType::Direct),
            sampler_pool_length,
            false,
        );
        Some((sp, sampler_index_var))
    } else {
        None
    };

    (new_ops, tex_pair, sampler_pair, texture_index_var)
}

/// Returns `true` unless all possible values of `handle` are constants, or are left over
/// from something other than a handle.
fn can_be_bindless_handle(
    handle: Operand,
    blocks: &[BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
) -> bool {
    let mut leaves = Vec::new();
    let mut visited = Vec::new();
    collect_handle_leaves(handle, blocks, def_map, &mut visited, &mut leaves);
    leaves.iter().any(|&leaf| {
        leaf.op_type != OperandType::Constant && !is_dead_non_handle_leaf(leaf, blocks, def_map)
    })
}

/// Returns `true` when the bindless handle source is known to be suitable for
/// pool-based bindless access (constant buffer, shader input, storage buffer load,
/// or phi/bit-packing expressions combining those with constants).
fn is_bindless_access_allowed(
    handle: Operand,
    blocks: &[BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
) -> bool {
    let mut visited = Vec::new();
    is_bindless_handle_expr_allowed(handle, blocks, def_map, &mut visited, 0)
}

/// Recursively checks whether `operand` is a valid dynamic bindless handle
/// expression (constant buffer, input/SSBO load, phi over valid handles, or
/// bit-packing via `Copy`/`BitwiseOr`/`BitwiseAnd`/`ShiftLeft` of valid handles
/// and constants).
fn is_bindless_handle_expr_allowed(
    operand: Operand,
    blocks: &[BasicBlock],
    def_map: &HashMap<i32, (usize, usize)>,
    visited: &mut Vec<i32>,
    depth: usize,
) -> bool {
    if depth > 12 {
        return false;
    }
    if operand.op_type == OperandType::ConstantBuffer {
        return true;
    }
    if operand.op_type != OperandType::LocalVariable {
        return false;
    }
    if visited.contains(&operand.value) {
        return true;
    }
    visited.push(operand.value);

    if is_phi_or_select(operand, blocks, def_map) {
        let mut leaves = Vec::new();
        let mut phi_visited = Vec::new();
        collect_handle_leaves(operand, blocks, def_map, &mut phi_visited, &mut leaves);
        if leaves.is_empty() {
            return false;
        }
        let mut any_non_const = false;
        for src in leaves {
            if matches!(src.op_type, OperandType::Undefined | OperandType::Constant)
                || is_dead_non_handle_leaf(src, blocks, def_map)
            {
                continue;
            }
            any_non_const = true;
            if !is_bindless_handle_expr_allowed(src, blocks, def_map, visited, depth + 1) {
                return false;
            }
        }
        return any_non_const;
    }

    if let Some(op) = find_def_op(blocks, def_map, operand) {
        if op.inst == Instruction::LOAD
            && matches!(
                op.storage_kind,
                StorageKind::Input
                    | StorageKind::StorageBuffer
                    | StorageKind::ConstantBuffer
                    | StorageKind::GlobalMemory
            )
        {
            return true;
        }
        // `global_to_storage` lowers `LDG` to helper calls (`BdaGlobalLoad*` or
        // multi-target `LoadStorageBuffer*`); allow dynamic bindless handles
        // loaded through those calls to resolve against the texture/sampler pool.
        if op.inst == Instruction::CALL {
            return true;
        }
        if op.inst == Instruction::COPY && op.sources_count() == 1 {
            return is_bindless_handle_expr_allowed(
                *op.source(0),
                blocks,
                def_map,
                visited,
                depth + 1,
            );
        }
        if matches!(
            op.inst,
            Instruction::BITWISE_OR
                | Instruction::BITWISE_AND
                | Instruction::SHIFT_LEFT
                | Instruction::SHIFT_RIGHT_U32
                | Instruction::BITFIELD_INSERT
                | Instruction::BITFIELD_EXTRACT_U32
                | Instruction::ADD
        ) && op.sources_count() >= 2
        {
            let mut any_non_const = false;
            for idx in 0..op.sources_count() {
                let s = *op.source(idx);
                if s.op_type == OperandType::Constant {
                    continue;
                }
                any_non_const = true;
                if !is_bindless_handle_expr_allowed(s, blocks, def_map, visited, depth + 1) {
                    return false;
                }
            }
            return any_non_const;
        }
    }

    false
}

// ---------------------------------------------------------------------------
// SetHandle
// ---------------------------------------------------------------------------

/// Rewrites the sampler type if needed and sets the descriptor binding on the
/// texture operation.
#[allow(clippy::too_many_arguments)]
fn set_handle(
    blocks: &mut [BasicBlock],
    block_index: usize,
    op_index: usize,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    cbuf_offset: i32,
    cbuf_slot: i32,
    rewrite_sampler_type: bool,
    is_image: bool,
) {
    if rewrite_sampler_type {
        rewrite_type(
            blocks,
            block_index,
            op_index,
            gpu_accessor,
            cbuf_offset,
            cbuf_slot,
            is_image,
        );
    }

    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op()
        .unwrap();
    let inst = tex_op.op.inst;
    let sampler_type = tex_op.sampler_type;
    let format = tex_op.format;
    let flags = tex_op.flags & !TextureFlags::BINDLESS;

    let pair = resource_manager.get_texture_or_image_binding(
        inst,
        sampler_type,
        format,
        flags,
        cbuf_slot,
        cbuf_offset,
        1,
        false,
    );

    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op_mut()
        .unwrap();
    tex_op.set_binding(pair.set_index, pair.binding);
}

/// Rewrites the sampler type on the texture operation when the encoded type
/// is inaccurate (e.g. `TextureBuffer` that should be `Texture1D`).
fn rewrite_type(
    blocks: &mut [BasicBlock],
    block_index: usize,
    op_index: usize,
    gpu_accessor: &dyn GpuAccessor,
    cbuf_offset: i32,
    cbuf_slot: i32,
    is_image: bool,
) {
    let new_type = gpu_accessor.query_sampler_type(cbuf_offset, cbuf_slot);

    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op_mut()
        .unwrap();

    if tex_op.op.inst.is_texture_query() {
        tex_op.sampler_type = new_type;
        return;
    }

    if tex_op.sampler_type == SamplerType::TEXTURE_BUFFER && new_type == SamplerType::TEXTURE_1D {
        let mut coords_count: usize = 2;
        let mut final_type = new_type;

        if SAMPLE_1D_AS_2D {
            final_type = SamplerType::TEXTURE_2D;
            tex_op.insert_source(coords_count, Operand::constant(0));
            coords_count += 1;
        }

        if !is_image
            && tex_op.flags.contains(TextureFlags::INT_COORDS)
            && !tex_op.flags.contains(TextureFlags::LOD_LEVEL)
        {
            tex_op.set_lod_level_flag();
            tex_op.insert_source(coords_count, Operand::constant(0));
        }

        tex_op.sampler_type = final_type;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::enums::{ShaderStage, TextureFormat};
    use crate::gpu_accessor::NullGpuAccessor;
    use crate::ir::TextureOperation;

    fn make_resource_manager() -> ResourceManager {
        ResourceManager::new(ShaderStage::Fragment, Arc::new(NullGpuAccessor), None)
    }

    #[test]
    fn cross_block_shifted_sampler_id_converts_bindless_sample() {
        // Block 0 defines `shifted = cbuf(slot=2, off=4) << 20` and
        // `combined = shifted | cbuf(slot=2, off=8)`.
        // Block 1 samples with `combined` across a CFG edge.
        let shifted_var = Operand::local(100);
        let combined_var = Operand::local(101);
        let dest_var = Operand::local(102);

        let mut b0 = BasicBlock::new();
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::SHIFT_LEFT,
            Some(shifted_var),
            vec![Operand::from_cbuf(2, 4), Operand::constant(20)],
        )));
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BITWISE_OR,
            Some(combined_var),
            vec![shifted_var, Operand::from_cbuf(2, 8)],
        )));

        let mut b1 = BasicBlock::new();
        let tex_op = TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::BINDLESS,
            0,
            0,
            0,
            vec![dest_var],
            vec![combined_var, Operand::constant(0), Operand::constant(0)],
        );
        b1.operations.push(IrNode::TextureOp(Box::new(tex_op)));

        let mut blocks = vec![b0, b1];
        let mut rm = make_resource_manager();
        let gpu = NullGpuAccessor;

        run_pass(&mut blocks, 1, &mut rm, &gpu);

        let tex = blocks[1].operations[0]
            .as_texture_op()
            .expect("bindless texture op should be converted rather than deleted");
        assert!(!tex.flags.contains(TextureFlags::BINDLESS));
    }

    #[test]
    fn cross_block_storage_buffer_load_generates_bindless_pool_access() {
        // Block 0 loads a handle from a storage buffer; block 1 samples it.
        let handle_var = Operand::local(200);
        let dest_var = Operand::local(201);

        let mut b0 = BasicBlock::new();
        b0.operations.push(IrNode::Op(Operation::with_storage(
            Instruction::LOAD,
            StorageKind::StorageBuffer,
            Some(handle_var),
            vec![Operand::constant(0), Operand::constant(0)],
        )));

        let mut b1 = BasicBlock::new();
        let tex_op = TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::BINDLESS,
            0,
            0,
            0,
            vec![dest_var],
            vec![handle_var, Operand::constant(0), Operand::constant(0)],
        );
        b1.operations.push(IrNode::TextureOp(Box::new(tex_op)));

        let mut blocks = vec![b0, b1];
        let mut rm = make_resource_manager();
        let gpu = NullGpuAccessor;

        run_pass(&mut blocks, 1, &mut rm, &gpu);

        assert!(
            blocks[1]
                .operations
                .iter()
                .any(|n| n.as_texture_op().is_some()),
            "cross-block storage-buffer bindless access should lower to pool array, not zero"
        );
    }

    #[test]
    fn nested_phi_of_distinct_bitwise_or_handles_generates_bindless_pool_access() {
        // Mirrors Wolfenstein II's `blk=b7 phi=[b4:phi(...), b5:BitwiseOr(cbufA, cbufB << 20)]`.
        let shift_a = Operand::local(300);
        let comb_a = Operand::local(301);
        let shift_b = Operand::local(302);
        let comb_b = Operand::local(303);
        let inner_phi_var = Operand::local(304);
        let outer_phi_var = Operand::local(305);
        let dest_var = Operand::local(306);

        let mut b0 = BasicBlock::new();
        b0.index = 0;
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::SHIFT_LEFT,
            Some(shift_a),
            vec![Operand::from_cbuf(2, 4), Operand::constant(20)],
        )));
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BITWISE_OR,
            Some(comb_a),
            vec![Operand::from_cbuf(2, 8), shift_a],
        )));

        let mut b1 = BasicBlock::new();
        b1.index = 1;
        b1.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::SHIFT_LEFT,
            Some(shift_b),
            vec![Operand::from_cbuf(2, 12), Operand::constant(20)],
        )));
        b1.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BITWISE_OR,
            Some(comb_b),
            vec![Operand::from_cbuf(2, 16), shift_b],
        )));

        let mut b2 = BasicBlock::new();
        b2.index = 2;
        let mut inner_phi = PhiNode::new(inner_phi_var);
        inner_phi.add_source(0, comb_a);
        inner_phi.add_source(1, Operand::from_cbuf(2, 20));
        b2.operations.push(IrNode::Phi(inner_phi));

        let mut b3 = BasicBlock::new();
        b3.index = 3;
        let mut outer_phi = PhiNode::new(outer_phi_var);
        outer_phi.add_source(2, inner_phi_var);
        outer_phi.add_source(1, comb_b);
        b3.operations.push(IrNode::Phi(outer_phi));
        let tex_op = TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::BINDLESS,
            0,
            0,
            0,
            vec![dest_var],
            vec![outer_phi_var, Operand::constant(0), Operand::constant(0)],
        );
        b3.operations.push(IrNode::TextureOp(Box::new(tex_op)));

        let mut blocks = vec![b0, b1, b2, b3];
        let mut rm = make_resource_manager();
        let gpu = NullGpuAccessor;

        run_pass(&mut blocks, 3, &mut rm, &gpu);

        assert!(
            blocks[3]
                .operations
                .iter()
                .any(|n| n.as_texture_op().is_some()),
            "nested phi over distinct BitwiseOr handles should lower to pool array, not zero"
        );
    }

    #[test]
    fn phi_with_constant_fallback_arm_in_bitwise_or_generates_bindless_pool_access() {
        let v_mask_and = emitter_context::local();
        let v_tex_phi = emitter_context::local();
        let v_cb_phi = emitter_context::local();
        let v_samp_and = emitter_context::local();
        let v_comb = emitter_context::local();
        let v_outer = emitter_context::local();
        let dest_var = emitter_context::local();

        let mut b0 = BasicBlock::new();
        b0.index = 0;

        let mut b1 = BasicBlock::new();
        b1.index = 1;
        b1.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BITWISE_AND,
            Some(v_mask_and),
            vec![Operand::constant(0xf_ffff), Operand::from_cbuf(2, 23)],
        )));

        let mut b2 = BasicBlock::new();
        b2.index = 2;
        let mut tex_phi = PhiNode::new(v_tex_phi);
        tex_phi.add_source(0, Operand::constant(0xf_ffff));
        tex_phi.add_source(1, v_mask_and);
        b2.operations.push(IrNode::Phi(tex_phi));

        let mut cb_phi = PhiNode::new(v_cb_phi);
        cb_phi.add_source(0, Operand::undefined());
        cb_phi.add_source(1, Operand::from_cbuf(2, 23));
        b2.operations.push(IrNode::Phi(cb_phi));

        b2.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BITWISE_AND,
            Some(v_samp_and),
            vec![Operand::from_cbuf(1, 3), v_cb_phi],
        )));
        b2.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BITWISE_OR,
            Some(v_comb),
            vec![v_tex_phi, v_samp_and],
        )));

        let mut b3 = BasicBlock::new();
        b3.index = 3;
        let mut outer = PhiNode::new(v_outer);
        outer.add_source(1, v_cb_phi);
        outer.add_source(2, v_comb);
        b3.operations.push(IrNode::Phi(outer));
        b3.operations
            .push(IrNode::TextureOp(Box::new(TextureOperation::new(
                Instruction::TEXTURE_SAMPLE,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                TextureFlags::BINDLESS,
                0,
                0,
                0,
                vec![dest_var],
                vec![v_outer, Operand::constant(0), Operand::constant(0)],
            ))));

        let mut blocks = vec![b0, b1, b2, b3];
        let mut rm = make_resource_manager();
        let gpu = NullGpuAccessor;

        run_pass(&mut blocks, 3, &mut rm, &gpu);

        assert!(
            blocks[3]
                .operations
                .iter()
                .any(|n| n.as_texture_op().is_some()),
            "phi with constant fallback arm inside BitwiseOr should lower to pool array, not zero"
        );
    }

    #[test]
    fn nested_dead_phi_inside_bitwise_or_lowers_to_pool_array() {
        // Reproduces Witcher 3's bindless pattern where a texture handle phi arm
        // comes from a nested dead phi whose leaves are FP32 / unmapped register
        // values on non-executing branches, combined with a valid CB handle via
        // `BITWISE_OR`. Flattening nested phis must prune the dead leaves cleanly.
        let v_fp = emitter_context::local();
        let v_unmapped = emitter_context::local();
        let v_dead_phi = emitter_context::local();
        let v_tex_phi = emitter_context::local();
        let v_comb = emitter_context::local();
        let dest_var = emitter_context::local();

        let mut b0 = BasicBlock::new();
        b0.index = 0;
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::ADD | Instruction::FP32,
            Some(v_fp),
            vec![Operand::constant(0), Operand::constant(0)],
        )));

        let mut b1 = BasicBlock::new();
        b1.index = 1;
        let mut dead_phi = PhiNode::new(v_dead_phi);
        dead_phi.add_source(0, v_fp);
        dead_phi.add_source(2, v_unmapped);
        b1.operations.push(IrNode::Phi(dead_phi));

        let mut b2 = BasicBlock::new();
        b2.index = 2;
        let mut tex_phi = PhiNode::new(v_tex_phi);
        tex_phi.add_source(1, v_dead_phi);
        tex_phi.add_source(0, Operand::from_cbuf(2, 16));
        b2.operations.push(IrNode::Phi(tex_phi));
        b2.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BITWISE_OR,
            Some(v_comb),
            vec![v_tex_phi, Operand::constant(0x0010_0000)],
        )));
        b2.operations
            .push(IrNode::TextureOp(Box::new(TextureOperation::new(
                Instruction::TEXTURE_SAMPLE,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                TextureFlags::BINDLESS,
                0,
                0,
                0,
                vec![dest_var],
                vec![v_comb, Operand::constant(0), Operand::constant(0)],
            ))));

        let mut blocks = vec![b0, b1, b2];
        let mut rm = make_resource_manager();
        let gpu = NullGpuAccessor;

        run_pass(&mut blocks, 2, &mut rm, &gpu);

        assert!(
            blocks[2]
                .operations
                .iter()
                .any(|n| n.as_texture_op().is_some()),
            "nested dead phi (FP32 + unmapped local) inside BitwiseOr must lower cleanly"
        );
    }

    #[test]
    fn conditional_select_bindless_handles_survive_elimination() {
        // Reproduces minidt_08 branchless if-conversion / deferred Ampere write
        // commits turning predicated texture handles from `PhiNode` into
        // `CONDITIONAL_SELECT`. Both single-CB handles (with dead/undef arm)
        // and dynamic handles (CB vs 0 or LDG/CALL vs 0) must lower cleanly
        // instead of failing handle discovery and being replaced with `0`.
        let v_pred = emitter_context::local();
        let v_undef = Operand::undefined();
        let v_sel_cb = emitter_context::local();
        let v_sel_dyn = emitter_context::local();
        let v_dest1 = emitter_context::local();
        let v_dest2 = emitter_context::local();

        let mut b0 = BasicBlock::new();
        b0.index = 0;
        // 1) Predicated single CB handle: `sel(pred, c[2][16], undef)` -> single bound texture.
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::CONDITIONAL_SELECT,
            Some(v_sel_cb),
            vec![v_pred, Operand::from_cbuf(2, 16), v_undef],
        )));
        b0.operations
            .push(IrNode::TextureOp(Box::new(TextureOperation::new(
                Instruction::TEXTURE_SAMPLE,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                TextureFlags::BINDLESS,
                0,
                0,
                0,
                vec![v_dest1],
                vec![v_sel_cb, Operand::constant(0), Operand::constant(0)],
            ))));
        // 2) Predicated dynamic handle: `sel(pred, c[2][20], 0)` -> pool-based bindless array.
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::CONDITIONAL_SELECT,
            Some(v_sel_dyn),
            vec![v_pred, Operand::from_cbuf(2, 20), Operand::constant(0)],
        )));
        b0.operations
            .push(IrNode::TextureOp(Box::new(TextureOperation::new(
                Instruction::TEXTURE_SAMPLE,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                TextureFlags::BINDLESS,
                0,
                0,
                0,
                vec![v_dest2],
                vec![v_sel_dyn, Operand::constant(0), Operand::constant(0)],
            ))));

        let mut blocks = vec![b0];
        let mut rm = make_resource_manager();
        let gpu = NullGpuAccessor;

        run_pass(&mut blocks, 0, &mut rm, &gpu);

        let tex_ops: Vec<_> = blocks[0]
            .operations
            .iter()
            .filter_map(|n| n.as_texture_op())
            .collect();
        assert_eq!(
            tex_ops.len(),
            2,
            "both CONDITIONAL_SELECT bindless texture ops must survive elimination"
        );
        assert!(
            !tex_ops[0].flags.contains(TextureFlags::BINDLESS),
            "single-CB CONDITIONAL_SELECT must lower to a bound texture"
        );
        assert!(
            !tex_ops[1].flags.contains(TextureFlags::BINDLESS),
            "dynamic CONDITIONAL_SELECT must lower to a pool-based bindless array"
        );
    }

    #[test]
    fn predicated_conditional_select_cb_resolves_to_static_bound_texture_not_direct_pool() {
        // Reproduces `@P0 MOV R5, c[2][20]; @P0 TEX(R5)` after minidt_08
        // branchless if-conversion: `R5 = CONDITIONAL_SELECT(P0, c[2][20], 0)`
        // sampled inside a `P0`-guarded block MUST resolve statically to the
        // single bound texture `c[2][20]` (NOT a `TextureHandleType::Direct`
        // full-TIC-pool bindless array, which would materialize 10,000+ stale
        // descriptors and blow past 4 GiB VRAM).
        let v_pred = emitter_context::local();
        let v_sel = emitter_context::local();
        let v_dest = emitter_context::local();

        let mut b0 = BasicBlock::new();
        b0.index = 0;
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::CONDITIONAL_SELECT,
            Some(v_sel),
            vec![v_pred, Operand::from_cbuf(2, 20), Operand::constant(0)],
        )));
        b0.operations.push(IrNode::Op(Operation::with_dest(
            Instruction::BRANCH_IF_FALSE,
            None,
            vec![v_pred],
        )));
        b0.set_next(Some(1));
        b0.set_branch(Some(2));

        let mut b1 = BasicBlock::new();
        b1.index = 1;
        b1.predecessors.push(0);
        b1.operations
            .push(IrNode::TextureOp(Box::new(TextureOperation::new(
                Instruction::TEXTURE_SAMPLE,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                TextureFlags::BINDLESS,
                0,
                0,
                0,
                vec![v_dest],
                vec![v_sel, Operand::constant(0), Operand::constant(0)],
            ))));

        let mut b2 = BasicBlock::new();
        b2.index = 2;
        b2.predecessors.push(0);

        let mut blocks = vec![b0, b1, b2];
        let mut rm = make_resource_manager();
        let gpu = NullGpuAccessor;

        run_pass(&mut blocks, 1, &mut rm, &gpu);

        let tex_ops: Vec<_> = blocks[1]
            .operations
            .iter()
            .filter_map(|n| n.as_texture_op())
            .collect();
        assert_eq!(tex_ops.len(), 1);
        assert!(
            !tex_ops[0].flags.contains(TextureFlags::BINDLESS),
            "handle must be lowered"
        );
        assert!(
            !rm.is_array_of_textures_or_images(tex_ops[0].set, tex_ops[0].binding, false),
            "predicated CB handle must lower to a single bound texture, NOT a direct bindless pool array"
        );
        assert_eq!(
            rm.try_get_cbuf_slot_and_handle_for_texture(tex_ops[0].binding),
            Some((2, 20))
        );
    }

    /// Runs the pass on a sample with a handle that is loaded from `storage_kind` and then
    /// processed by `inst`, if any. Returns the node that defines the result.
    fn lower_sample_with_handle(
        storage_kind: StorageKind,
        inst: Option<Instruction>,
    ) -> (IrNode, ResourceManager) {
        let constant = Operand::constant(4);
        let mut handle = emitter_context::local();
        let dest = emitter_context::local();
        let mut block = BasicBlock::with_index(0);
        block.append(IrNode::Op(Operation::with_storage(
            Instruction::LOAD,
            storage_kind,
            Some(handle),
            vec![constant, constant],
        )));
        if let Some(inst) = inst {
            let sources = vec![handle, constant];
            handle = emitter_context::local();
            block.append(IrNode::Op(Operation::with_dest(
                inst,
                Some(handle),
                sources,
            )));
        }
        block.append(IrNode::TextureOp(Box::new(TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::BINDLESS,
            0,
            0,
            0,
            vec![dest],
            vec![handle, Operand::constant(0), Operand::constant(0)],
        ))));
        let mut blocks = vec![block];
        let mut rm = make_resource_manager();
        run_pass(&mut blocks, 0, &mut rm, &NullGpuAccessor);
        let mut operations = blocks.remove(0).operations.into_iter();
        let node = operations.find(|node| node.dest() == Some(&dest)).unwrap();
        (node, rm)
    }

    #[test]
    fn handles_of_unrecognized_origin_use_the_pools() {
        for (storage_kind, inst) in [
            (StorageKind::LocalMemory, None),
            (StorageKind::SharedMemory, None),
            (StorageKind::StorageBuffer, Some(Instruction::MULTIPLY)),
            (StorageKind::StorageBuffer, Some(Instruction::SUBTRACT)),
            (
                StorageKind::StorageBuffer,
                Some(Instruction::SHIFT_RIGHT_S32),
            ),
        ] {
            let (node, rm) = lower_sample_with_handle(storage_kind, inst);
            let tex_op = node
                .as_texture_op()
                .unwrap_or_else(|| panic!("{storage_kind:?} {inst:?} must not be zeroed"));
            assert!(!tex_op.flags.contains(TextureFlags::BINDLESS));
            assert!(rm.is_array_of_textures_or_images(tex_op.set, tex_op.binding, false));
        }
    }

    #[test]
    fn values_that_are_not_handles_are_still_zeroed() {
        let inst = Instruction::MULTIPLY | Instruction::FP32;
        let (node, _) = lower_sample_with_handle(StorageKind::StorageBuffer, Some(inst));
        let op = node.as_operation().unwrap();
        assert_eq!(op.inst, Instruction::COPY);
        assert_eq!(*op.source(0), Operand::constant(0));
    }
}
