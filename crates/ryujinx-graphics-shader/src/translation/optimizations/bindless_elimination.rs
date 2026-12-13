//! Bindless elimination pass.
//!
//! Rewrites texture operations that reference bindless handles to use
//! concrete descriptor bindings. Recognises patterns produced by the
//! compiler for separate texture and sampler handles:
//!
//! - Direct constant-buffer handle.
//! - `BitwiseOr` of two constant-buffer handles (masked, shifted or
//!   constant patterns).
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
use crate::translation::optimizations::bindless_to_array;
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
    let phi_nodes: Vec<PhiNode> = blocks[block_index]
        .operations
        .iter()
        .filter_map(|n| match n {
            IrNode::Phi(p) => Some(p.clone()),
            _ => None,
        })
        .collect();

    let def_map = build_def_map(&blocks[block_index]);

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
            &phi_nodes,
            &def_map,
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
            &phi_nodes,
            resource_manager,
            gpu_accessor,
            i,
        ) {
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
        // Advance past the inserted copies.
        i += n_dests;
    }
}

// ---------------------------------------------------------------------------
// Analysis helpers
// ---------------------------------------------------------------------------

/// Map `LocalVariable` id -> index in `block.operations` of the defining
/// node.
fn build_def_map(block: &BasicBlock) -> HashMap<i32, usize> {
    let mut map = HashMap::new();
    for (idx, node) in block.operations.iter().enumerate() {
        if let Some(d) = node.dest() {
            if d.op_type == OperandType::LocalVariable {
                map.insert(d.value, idx);
            }
        }
    }
    map
}

/// Returns the defining [`Operation`] for a `LocalVariable` operand.
fn find_def_op<'a>(
    block: &'a BasicBlock,
    def_map: &HashMap<i32, usize>,
    operand: Operand,
) -> Option<&'a Operation> {
    if operand.op_type != OperandType::LocalVariable {
        return None;
    }
    let &idx = def_map.get(&operand.value)?;
    block.operations[idx].as_operation()
}

/// See-through a phi node where all sources are semantically the same
/// `BitwiseOr` of two constant-buffer operands.
fn try_get_operation<'a>(
    operand: Operand,
    block: &'a BasicBlock,
    def_map: &HashMap<i32, usize>,
    phi_nodes: &[PhiNode],
) -> Option<&'a Operation> {
    if operand.op_type == OperandType::LocalVariable {
        if let Some(phi) = find_phi_for_operand(operand, phi_nodes) {
            if phi.sources_count() == 0 {
                return None;
            }
            let first = *phi.source(0);
            for idx in 1..phi.sources_count() {
                if !is_same_operand_deep(first, *phi.source(idx), block, def_map) {
                    return None;
                }
            }
            return find_def_op(block, def_map, first);
        }
    }
    find_def_op(block, def_map, operand)
}

/// Deep operand comparison: for two `LocalVariable` operands, check whether
/// they are both defined by `BitwiseOr` of the same constant-buffer
/// sources.
fn is_same_operand_deep(
    x: Operand,
    y: Operand,
    block: &BasicBlock,
    def_map: &HashMap<i32, usize>,
) -> bool {
    if x.op_type != OperandType::LocalVariable || y.op_type != OperandType::LocalVariable {
        return false;
    }
    let (Some(x_op), Some(y_op)) = (
        find_def_op(block, def_map, x),
        find_def_op(block, def_map, y),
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

/// Finds a phi node whose destination matches `operand`.
fn find_phi_for_operand(operand: Operand, phi_nodes: &[PhiNode]) -> Option<&PhiNode> {
    if operand.op_type != OperandType::LocalVariable {
        return None;
    }
    phi_nodes.iter().find(|phi| {
        phi.dest
            .as_ref()
            .is_some_and(|d| d.op_type == OperandType::LocalVariable && d.value == operand.value)
    })
}

/// For a `BitwiseAnd` operation, returns the constant-buffer source when the
/// other source matches the given `mask`.
#[allow(clippy::cast_sign_loss)]
fn get_source_for_masked_handle(
    op: &Operation,
    mask: u32,
    def_map: &HashMap<i32, usize>,
    block: &BasicBlock,
) -> Option<Operand> {
    let src0 = resolve_operand(*op.source(0), block, def_map);
    let src1 = resolve_operand(*op.source(1), block, def_map);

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
fn resolve_operand(operand: Operand, block: &BasicBlock, def_map: &HashMap<i32, usize>) -> Operand {
    if operand.op_type != OperandType::LocalVariable {
        return operand;
    }
    let Some(op) = find_def_op(block, def_map, operand) else {
        return operand;
    };
    if op.inst == Instruction::COPY && op.sources_count() == 1 {
        return *op.source(0);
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
    phi_nodes: &[PhiNode],
    def_map: &HashMap<i32, usize>,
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
            phi_nodes,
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
            phi_nodes,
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
    phi_nodes: &[PhiNode],
    def_map: &HashMap<i32, usize>,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    op_index: usize,
) -> bool {
    let block = &blocks[block_index];
    let tex_op = block.operations[op_index].as_texture_op().unwrap();

    let mut bindless_handle = *tex_op.op.source(0);

    // See through Shuffle (used by some textureGrad implementations).
    if let Some(shuffle_op) = find_def_op(block, def_map, bindless_handle) {
        if shuffle_op.inst == Instruction::SHUFFLE {
            bindless_handle = *shuffle_op.source(0);
        }
    }

    // Resolve through phi nodes.
    bindless_handle = crate::translation::optimizations::utils::find_last_operation(
        bindless_handle,
        blocks,
        block_index,
        phi_nodes,
        true,
    );

    let block = &blocks[block_index];
    let tex_op = block.operations[op_index].as_texture_op().unwrap();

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
    let block = &blocks[block_index];
    let Some(combine_op) = try_get_operation(bindless_handle, block, def_map, phi_nodes) else {
        return false;
    };
    if combine_op.inst != Instruction::BITWISE_OR {
        return false;
    }

    let raw_src0 = *combine_op.source(0);
    let raw_src1 = *combine_op.source(1);

    // Resolve through phi nodes.
    let src0_resolved = crate::translation::optimizations::utils::find_last_operation(
        raw_src0,
        blocks,
        block_index,
        phi_nodes,
        true,
    );
    let src1_resolved = crate::translation::optimizations::utils::find_last_operation(
        raw_src1,
        blocks,
        block_index,
        phi_nodes,
        true,
    );

    // Canonicalise: constant always as src1.
    let (mut src0, mut src1) = if src0_resolved.op_type == OperandType::Constant
        && src1_resolved.op_type != OperandType::Constant
    {
        (src1_resolved, src0_resolved)
    } else {
        (src0_resolved, src1_resolved)
    };

    let block = &blocks[block_index];
    let mut handle_type = TextureHandleType::SeparateSamplerHandle;

    let src0_def = find_def_op(block, def_map, src0);
    let src1_def = find_def_op(block, def_map, src1);

    // Masked pattern: both sides are BitwiseAnd with complementary masks.
    if let (Some(src0_op), Some(src1_op)) = (src0_def, src1_def) {
        if src0_op.inst == Instruction::BITWISE_AND && src1_op.inst == Instruction::BITWISE_AND {
            let mut tex_src = get_source_for_masked_handle(src0_op, 0xF_FFFF, def_map, block);
            let mut samp_src = get_source_for_masked_handle(src1_op, 0xFFF0_0000, def_map, block);

            // OR is commutative -- try swapping.
            if tex_src.is_none() || samp_src.is_none() {
                tex_src = get_source_for_masked_handle(src1_op, 0xF_FFFF, def_map, block);
                samp_src = get_source_for_masked_handle(src0_op, 0xFFF0_0000, def_map, block);
            }

            let (Some(t), Some(s)) = (tex_src, samp_src) else {
                return false;
            };
            src0 = t;
            src1 = s;
        } else if src0_op.inst == Instruction::SHIFT_LEFT {
            if let Some(shift_src) = check_shift_left_20(src0_op) {
                src0 = src1;
                src1 = shift_src;
                handle_type = TextureHandleType::SeparateSamplerId;
            }
        }
    } else if let Some(src1_op) = src1_def {
        if src1_op.inst == Instruction::SHIFT_LEFT {
            if let Some(shift_src) = check_shift_left_20(src1_op) {
                src1 = shift_src;
                handle_type = TextureHandleType::SeparateSamplerId;
            }
        }
    } else if src1.op_type == OperandType::Constant && src1.value.trailing_zeros() >= 20 {
        handle_type = TextureHandleType::SeparateConstantSamplerHandle;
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
    phi_nodes: &[PhiNode],
    _def_map: &HashMap<i32, usize>,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    op_index: usize,
) -> bool {
    let tex_op = blocks[block_index].operations[op_index]
        .as_texture_op()
        .unwrap();
    let handle_src = *tex_op.op.source(0);

    let src0 = crate::translation::optimizations::utils::find_last_operation(
        handle_src,
        blocks,
        block_index,
        phi_nodes,
        true,
    );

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
// GenerateBindlessAccess
// ---------------------------------------------------------------------------

/// Generates pool-based bindless access with separate texture/sampler
/// indices. Returns `Some(n)` with the number of operations inserted before
/// `op_index` on success.
#[allow(clippy::too_many_arguments)]
fn generate_bindless_access(
    blocks: &mut [BasicBlock],
    block_index: usize,
    phi_nodes: &[PhiNode],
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

    if !is_bindless_access_allowed(bindless_handle, phi_nodes, &blocks[block_index]) {
        return None;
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

/// Returns `true` when the bindless handle source is allowed for pool-based
/// bindless access (constant buffer, shader input, or storage buffer load).
fn is_bindless_access_allowed(handle: Operand, phi_nodes: &[PhiNode], block: &BasicBlock) -> bool {
    if handle.op_type == OperandType::ConstantBuffer {
        return true;
    }

    // Check phi sources.
    if let Some(phi) = find_phi_for_operand(handle, phi_nodes) {
        for i in 0..phi.sources_count() {
            let src = *phi.source(i);
            if find_phi_for_operand(src, phi_nodes).is_none()
                && !is_single_operand_allowed(src, block)
            {
                return false;
            }
        }
        return true;
    }

    is_single_operand_allowed(handle, block)
}

/// Check a single operand against the allowed patterns for bindless access.
fn is_single_operand_allowed(operand: Operand, block: &BasicBlock) -> bool {
    if operand.op_type == OperandType::ConstantBuffer {
        return true;
    }

    if operand.op_type == OperandType::LocalVariable {
        for node in &block.operations {
            if let Some(op) = node.as_operation() {
                if let Some(d) = op.dests.first() {
                    if d.op_type == OperandType::LocalVariable
                        && d.value == operand.value
                        && op.inst == Instruction::LOAD
                        && (op.storage_kind == StorageKind::Input
                            || op.storage_kind == StorageKind::StorageBuffer)
                    {
                        return true;
                    }
                }
            }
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
