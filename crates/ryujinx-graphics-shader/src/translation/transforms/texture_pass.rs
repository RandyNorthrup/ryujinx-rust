// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture pass.
//!
//! Rewrites texture operations to insert scale factors for
//! resolution-independent rendering, normalise coordinates,
//! add gather bias, emulate non-constant offsets, and normalise
//! SNORM format reads.

use std::collections::HashMap;

use crate::enums::{SamplerType, ShaderStage, TextureFormat};
use crate::gpu_accessor::GpuAccessor;
use crate::ir::{
    BasicBlock, Instruction, IrNode, Operand, OperandType, Operation, TextureFlags,
    TextureOperation,
};
use crate::translation::emitter_context;
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::helper_function_manager::HelperFunctionManager;
use crate::translation::helper_function_name::HelperFunctionName;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::target::TargetLanguage;

/// Maximum level of detail of a texture.
const MAX_LOD: f32 = 15.0;

/// Returns `true` if this pass should run (always `true` in C#).
#[must_use]
pub const fn is_enabled(
    _gpu_accessor: &dyn GpuAccessor,
    _stage: ShaderStage,
    _target_language: TargetLanguage,
    _used_features: FeatureFlags,
) -> bool {
    true
}

/// Runs the texture pass across all basic blocks of a function so SSA
/// replacements (`TextureSizeUnscale`, `SnormNormalization`) update uses across
/// branch and loop boundaries too.
///
/// # Panics
///
/// Panics if a texture operation node is not actually a `TextureOp` variant.
pub fn run_pass_blocks(
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    blocks: &mut [BasicBlock],
    stage: ShaderStage,
) {
    for blk_index in 0..blocks.len() {
        run_pass_in_blocks(
            hfm,
            resource_manager,
            gpu_accessor,
            blocks,
            blk_index,
            stage,
        );
    }
}

/// Runs the texture pass over a single block.
///
/// # Panics
///
/// Panics if a texture operation node is not actually a `TextureOp` variant.
pub fn run_pass(
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    block: &mut BasicBlock,
    stage: ShaderStage,
) {
    run_pass_in_blocks(
        hfm,
        resource_manager,
        gpu_accessor,
        std::slice::from_mut(block),
        0,
        stage,
    );
}

/// Cache key for block-local reuse of gather-bias offsets on the same texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GatherBiasCacheKey {
    set: i32,
    binding: i32,
    sampler_type: SamplerType,
    handle: Option<Operand>,
}

fn invalidate_gather_bias_cache(
    cache: &mut HashMap<GatherBiasCacheKey, Vec<Operand>>,
    node: &IrNode,
) {
    if cache.is_empty() {
        return;
    }
    let dests: &[Operand] = match node {
        IrNode::Op(op) => &op.dests,
        IrNode::TextureOp(tex_op) => &tex_op.op.dests,
        IrNode::Phi(phi) => phi.dest.as_slice(),
        IrNode::Comment(_) => return,
    };
    if dests.is_empty() {
        return;
    }
    cache.retain(|key, _| key.handle.is_none_or(|handle| !dests.contains(&handle)));
}

fn run_pass_in_blocks(
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    stage: ShaderStage,
) {
    let mut gather_bias_cache: HashMap<GatherBiasCacheKey, Vec<Operand>> = HashMap::new();
    let mut i = 0;
    while i < blocks[blk_index].operations.len() {
        if blocks[blk_index].operations[i].as_texture_op().is_none() {
            invalidate_gather_bias_cache(&mut gather_bias_cache, &blocks[blk_index].operations[i]);
            i += 1;
            continue;
        }

        i = insert_texel_fetch_scale(hfm, resource_manager, &mut blocks[blk_index], stage, i);
        i = insert_texture_size_unscale(hfm, resource_manager, blocks, blk_index, stage, i);

        let inst = blocks[blk_index].operations[i]
            .as_texture_op()
            .unwrap()
            .op
            .inst;

        if inst == Instruction::TEXTURE_SAMPLE {
            i = insert_coord_normalization(
                hfm,
                resource_manager,
                gpu_accessor,
                blocks,
                blk_index,
                stage,
                i,
            );
            i = insert_coord_gather_bias(
                resource_manager,
                gpu_accessor,
                &mut blocks[blk_index],
                i,
                &mut gather_bias_cache,
            );
            i = insert_const_offsets(
                resource_manager,
                gpu_accessor,
                &mut blocks[blk_index],
                stage,
                i,
            );

            if let Some(tex_op) = blocks[blk_index]
                .operations
                .get(i)
                .and_then(IrNode::as_texture_op)
            {
                if tex_op.sampler_type == SamplerType::TEXTURE_BUFFER
                    && !gpu_accessor.query_host_supports_snorm_buffer_texture_format()
                {
                    i = insert_snorm_normalization(
                        resource_manager,
                        gpu_accessor,
                        blocks,
                        blk_index,
                        i,
                    );
                }
            }
        }

        if let Some(node) = blocks[blk_index].operations.get(i) {
            invalidate_gather_bias_cache(&mut gather_bias_cache, node);
        }

        i += 1;
    }
}

/// Returns the index of the first texture coordinate in `tex_op.op.sources`,
/// skipping any leading bindless handle, texture array index, and separate
/// sampler array index operands.
fn texture_coords_start_index(
    resource_manager: &ResourceManager,
    tex_op: &TextureOperation,
    is_image: bool,
) -> usize {
    let is_bindless = tex_op.flags.contains(TextureFlags::BINDLESS);
    let is_indexed =
        resource_manager.is_array_of_textures_or_images(tex_op.set, tex_op.binding, is_image);
    let is_separate_sampler_indexed = !is_image
        && tex_op.sampler_binding >= 0
        && resource_manager.is_array_of_textures_or_images(
            tex_op.sampler_set,
            tex_op.sampler_binding,
            false,
        );
    usize::from(is_bindless || is_indexed) + usize::from(is_separate_sampler_indexed)
}

// ---------------------------------------------------------------------------
// InsertTexelFetchScale
// ---------------------------------------------------------------------------

/// Inserts calls to the texel-fetch scale helper for integer-coordinate
/// texture samples and image loads. Returns the (possibly shifted) current
/// index.
fn insert_texel_fetch_scale(
    hfm: &mut HelperFunctionManager,
    resource_manager: &ResourceManager,
    block: &mut BasicBlock,
    stage: ShaderStage,
    idx: usize,
) -> usize {
    let tex_op = block.operations[idx].as_texture_op().unwrap();
    let is_bindless = tex_op.flags.contains(TextureFlags::BINDLESS);
    let int_coords = tex_op.flags.contains(TextureFlags::INT_COORDS);
    let is_image = is_image_instruction_with_scale(tex_op.op.inst);
    let is_indexed =
        resource_manager.is_array_of_textures_or_images(tex_op.set, tex_op.binding, is_image);
    let is_separate = tex_op.sampler_binding >= 0;
    let sampler_type = tex_op.sampler_type;
    let binding = tex_op.binding;
    let inst = tex_op.op.inst;

    if (is_image || (inst == Instruction::TEXTURE_SAMPLE && int_coords))
        && !is_bindless
        && !is_indexed
        && !is_separate
        && stage.supports_render_scale()
        && type_supports_scale(sampler_type)
    {
        let function_id = hfm.get_or_create_function_id(HelperFunctionName::TexelFetchScale);
        let sampler_index = if is_image {
            let tex_desc_len = resource_manager.get_texture_descriptors(false).len();
            #[allow(clippy::cast_sign_loss)]
            let img_idx = resource_manager.find_image_descriptor_index(binding) as usize;
            tex_desc_len + img_idx
        } else {
            #[allow(clippy::cast_sign_loss)]
            {
                resource_manager.find_texture_descriptor_index(binding) as usize
            }
        };

        let coords_count = sampler_type.dimensions() as usize;
        let coords_index = usize::from(is_bindless);
        let mut cur = idx;

        for index in 0..coords_count {
            let scaled_coord = emitter_context::local();
            let tex_op = block.operations[cur].as_texture_op().unwrap();
            let coord_src = *tex_op.op.source(coords_index + index);

            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let call_args = if stage == ShaderStage::Fragment {
                vec![
                    Operand::constant(function_id as i32),
                    coord_src,
                    Operand::constant(sampler_index as i32),
                    Operand::constant(index as i32),
                ]
            } else {
                vec![
                    Operand::constant(function_id as i32),
                    coord_src,
                    Operand::constant(sampler_index as i32),
                ]
            };

            block.operations.insert(
                cur,
                IrNode::Op(Operation::new(
                    Instruction::CALL,
                    0,
                    vec![scaled_coord],
                    call_args,
                )),
            );
            cur += 1; // shifted the tex op

            let tex_op = block.operations[cur].as_texture_op_mut().unwrap();
            tex_op.set_source(coords_index + index, scaled_coord);
        }
        cur
    } else {
        idx
    }
}

// ---------------------------------------------------------------------------
// InsertTextureSizeUnscale
// ---------------------------------------------------------------------------

/// Inserts calls to the texture-size-unscale helper after
/// `TextureQuerySize` operations. Returns the (possibly shifted) current
/// index.
fn insert_texture_size_unscale(
    hfm: &mut HelperFunctionManager,
    resource_manager: &ResourceManager,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    stage: ShaderStage,
    idx: usize,
) -> usize {
    let tex_op = blocks[blk_index].operations[idx].as_texture_op().unwrap();
    let is_bindless = tex_op.flags.contains(TextureFlags::BINDLESS);
    let is_indexed =
        resource_manager.is_array_of_textures_or_images(tex_op.set, tex_op.binding, false);
    let is_separate = tex_op.sampler_binding >= 0;
    let inst = tex_op.op.inst;
    let index_val = tex_op.op.index;
    let sampler_type = tex_op.sampler_type;
    let binding = tex_op.binding;

    if inst != Instruction::TEXTURE_QUERY_SIZE
        || index_val >= 2
        || is_bindless
        || is_indexed
        || is_separate
        || !stage.supports_render_scale()
        || !type_supports_scale(sampler_type)
    {
        return idx;
    }

    let function_id = hfm.get_or_create_function_id(HelperFunctionName::TextureSizeUnscale);
    let sampler_index = resource_manager.find_texture_descriptor_index(binding);

    let dests: Vec<Operand> = blocks[blk_index].operations[idx]
        .as_texture_op()
        .unwrap()
        .op
        .dests
        .clone();

    // Insert unscale calls after the current op, in reverse dest order.
    let mut after = idx;
    for dest in dests.iter().rev() {
        let unscaled_size = emitter_context::local();

        // Replace all downstream uses of `dest` across all basic blocks in the
        // function (simulates C# `dest.UseOps` replacement).
        replace_uses_in_blocks(blocks, blk_index, after + 1, *dest, unscaled_size);

        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let call_args = vec![
            Operand::constant(function_id as i32),
            *dest,
            Operand::constant(sampler_index),
        ];

        after += 1;
        blocks[blk_index].operations.insert(
            after,
            IrNode::Op(Operation::new(
                Instruction::CALL,
                0,
                vec![unscaled_size],
                call_args,
            )),
        );
    }

    idx
}

// ---------------------------------------------------------------------------
// InsertCoordNormalization
// ---------------------------------------------------------------------------

/// Normalises non-normalised texture coordinates by dividing by the
/// texture size. Returns the (possibly shifted) current index.
#[allow(clippy::too_many_arguments)]
fn insert_coord_normalization(
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    stage: ShaderStage,
    idx: usize,
) -> usize {
    let tex_op = blocks[blk_index].operations[idx].as_texture_op().unwrap();
    let is_bindless = tex_op.flags.contains(TextureFlags::BINDLESS);
    let is_indexed =
        resource_manager.is_array_of_textures_or_images(tex_op.set, tex_op.binding, false);
    let is_separate = tex_op.sampler_binding >= 0;
    let binding = tex_op.binding;

    if is_bindless || is_indexed || is_separate {
        return idx;
    }

    let Some((cbuf_slot, handle)) =
        resource_manager.try_get_cbuf_slot_and_handle_for_texture(binding)
    else {
        return idx;
    };

    let int_coords = blocks[blk_index].operations[idx]
        .as_texture_op()
        .unwrap()
        .flags
        .contains(TextureFlags::INT_COORDS);
    let is_coord_normalized = gpu_accessor.query_texture_coord_normalized(handle, cbuf_slot);

    if is_coord_normalized || int_coords {
        return idx;
    }

    let tex_op = blocks[blk_index].operations[idx].as_texture_op().unwrap();
    let sampler_type = tex_op.sampler_type;
    let format = tex_op.format;
    let flags = tex_op.flags;
    let set = tex_op.set;
    let tex_binding = tex_op.binding;
    let coords_count = sampler_type.dimensions() as usize;
    let base_type = SamplerType::from_bits(sampler_type.bits() & SamplerType::MASK);
    let norm_coords_count = if base_type == SamplerType::TEXTURE_CUBE {
        2
    } else {
        coords_count
    };

    let mut cur = idx;
    for index in 0..norm_coords_count {
        let coord_size = emitter_context::local();

        let tex_size_sources = vec![Operand::constant(0)];

        let tex_size_op = IrNode::TextureOp(Box::new(TextureOperation::new(
            Instruction::TEXTURE_QUERY_SIZE,
            sampler_type,
            format,
            flags,
            set,
            tex_binding,
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            {
                index as i32
            },
            vec![coord_size],
            tex_size_sources,
        )));

        let query_idx = cur;
        blocks[blk_index].operations.insert(cur, tex_size_op);
        cur += 1;

        resource_manager.set_usage_flags_for_texture_query(tex_binding, sampler_type);

        let source = *blocks[blk_index].operations[cur]
            .as_texture_op()
            .unwrap()
            .op
            .source(index);

        let coord_normalized = emitter_context::local();
        let i2f_result = generate_i2f(&mut blocks[blk_index], &mut cur, coord_size);

        blocks[blk_index].operations.insert(
            cur,
            IrNode::Op(Operation::new(
                Instruction::FP32 | Instruction::DIVIDE,
                0,
                vec![coord_normalized],
                vec![source, i2f_result],
            )),
        );
        cur += 1;

        let tex_op = blocks[blk_index].operations[cur]
            .as_texture_op_mut()
            .unwrap();
        tex_op.set_source(index, coord_normalized);

        // Run unscale on the texture size query we just inserted at `query_idx`.
        // Any CALL ops inserted immediately after `query_idx` shift `cur` forward.
        let prev_len = blocks[blk_index].operations.len();
        insert_texture_size_unscale(hfm, resource_manager, blocks, blk_index, stage, query_idx);
        cur += blocks[blk_index].operations.len() - prev_len;
    }

    cur
}

// ---------------------------------------------------------------------------
// InsertCoordGatherBias
// ---------------------------------------------------------------------------

/// Adds a small bias to gather coordinates for precision. Reuses the computed
/// per-axis bias across multiple gathers of the same texture within the same
/// basic block and computes `FMul(FDiv(1.0, i2f(size)), inv_scale)` where
/// `inv_scale = 1.0 / (1 << (prec + 1))` is an exact power of two so the scale
/// multiply can fuse with the subsequent coordinate add. Returns the (possibly
/// shifted) current index.
fn insert_coord_gather_bias(
    resource_manager: &ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    block: &mut BasicBlock,
    idx: usize,
    gather_bias_cache: &mut HashMap<GatherBiasCacheKey, Vec<Operand>>,
) -> usize {
    let tex_op = block.operations[idx].as_texture_op().unwrap();
    let is_bindless = tex_op.flags.contains(TextureFlags::BINDLESS);
    let is_gather = tex_op.flags.contains(TextureFlags::GATHER);
    let gather_bias_precision = gpu_accessor.query_host_gather_bias_precision();

    if !is_gather || gather_bias_precision <= 0 {
        return idx;
    }

    let is_indexed =
        resource_manager.is_array_of_textures_or_images(tex_op.set, tex_op.binding, false);
    let sampler_type = tex_op.sampler_type;
    let format = tex_op.format;
    let flags = tex_op.flags;
    let set = tex_op.set;
    let binding = tex_op.binding;
    let coords_count = sampler_type.dimensions() as usize;
    let coords_index = texture_coords_start_index(resource_manager, tex_op, false);
    let handle_opt = if is_bindless || is_indexed {
        Some(*tex_op.op.source(0))
    } else {
        None
    };

    let base_type = SamplerType::from_bits(sampler_type.bits() & SamplerType::MASK);
    let norm_coords_count = if base_type == SamplerType::TEXTURE_CUBE {
        2
    } else {
        coords_count
    };

    let cache_key = GatherBiasCacheKey {
        set,
        binding,
        sampler_type,
        handle: handle_opt,
    };

    let mut cur = idx;
    let biases = if let Some(cached) = gather_bias_cache.get(&cache_key) {
        cached.clone()
    } else {
        #[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
        let inv_scale = 1.0_f32 / ((1u64 << (gather_bias_precision.min(62) as u32 + 1)) as f32);

        let mut computed = Vec::with_capacity(norm_coords_count);
        for index in 0..norm_coords_count {
            let coord_size = emitter_context::local();
            let inv_size = emitter_context::local();
            let bias = emitter_context::local();

            let tex_size_sources = handle_opt.map_or_else(
                || vec![Operand::constant(0)],
                |handle_src| vec![handle_src, Operand::constant(0)],
            );

            block.operations.insert(
                cur,
                IrNode::TextureOp(Box::new(TextureOperation::new(
                    Instruction::TEXTURE_QUERY_SIZE,
                    sampler_type,
                    format,
                    flags,
                    set,
                    binding,
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    {
                        index as i32
                    },
                    vec![coord_size],
                    tex_size_sources,
                ))),
            );
            cur += 1;

            let i2f_result = generate_i2f(block, &mut cur, coord_size);

            block.operations.insert(
                cur,
                IrNode::Op(Operation::new(
                    Instruction::FP32 | Instruction::DIVIDE,
                    0,
                    vec![inv_size],
                    vec![Operand::const_f(1.0), i2f_result],
                )),
            );
            cur += 1;

            block.operations.insert(
                cur,
                IrNode::Op(Operation::new(
                    Instruction::FP32 | Instruction::MULTIPLY,
                    0,
                    vec![bias],
                    vec![inv_size, Operand::const_f(inv_scale)],
                )),
            );
            cur += 1;

            computed.push(bias);
        }

        gather_bias_cache.insert(cache_key, computed.clone());
        computed
    };

    for (index, &bias) in biases.iter().enumerate() {
        let source = *block.operations[cur]
            .as_texture_op()
            .unwrap()
            .op
            .source(coords_index + index);

        let coord_biased = emitter_context::local();

        block.operations.insert(
            cur,
            IrNode::Op(Operation::new(
                Instruction::FP32 | Instruction::ADD,
                0,
                vec![coord_biased],
                vec![source, bias],
            )),
        );
        cur += 1;

        let tex_op = block.operations[cur].as_texture_op_mut().unwrap();
        tex_op.set_source(coords_index + index, coord_biased);
    }

    cur
}

// ---------------------------------------------------------------------------
// InsertConstOffsets
// ---------------------------------------------------------------------------

/// Emulates non-constant texture offsets. Returns the (possibly shifted)
/// current index.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn insert_const_offsets(
    resource_manager: &ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    block: &mut BasicBlock,
    stage: ShaderStage,
    idx: usize,
) -> usize {
    let tex_op = block.operations[idx].as_texture_op().unwrap();
    let has_offset = tex_op.flags.contains(TextureFlags::OFFSET);
    let has_offsets = tex_op.flags.contains(TextureFlags::OFFSETS);
    let needs_offsets_emulation =
        has_offsets && !gpu_accessor.query_host_supports_texture_gather_offsets();
    let has_invalid_offset = needs_offsets_emulation
        || ((has_offset || has_offsets)
            && !gpu_accessor.query_host_supports_non_constant_texture_offset());
    let is_bindless = tex_op.flags.contains(TextureFlags::BINDLESS);

    if !has_invalid_offset {
        return idx;
    }

    extract_and_replace_offsets(
        resource_manager,
        block,
        stage,
        idx,
        has_offset,
        has_offsets,
        needs_offsets_emulation,
        is_bindless,
    )
}

/// Core logic for offset emulation, split out for line-count compliance.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools
)]
fn extract_and_replace_offsets(
    resource_manager: &ResourceManager,
    block: &mut BasicBlock,
    stage: ShaderStage,
    idx: usize,
    has_offset: bool,
    has_offsets: bool,
    needs_offsets_emulation: bool,
    is_bindless: bool,
) -> usize {
    let tex_op = block.operations[idx].as_texture_op().unwrap();
    let sampler_type = tex_op.sampler_type;
    let format = tex_op.format;
    let flags = tex_op.flags;
    let set = tex_op.set;
    let binding = tex_op.binding;
    let sampler_set = tex_op.sampler_set;
    let sampler_binding = tex_op.sampler_binding;
    let component_index = tex_op.op.index;

    let is_gather = flags.contains(TextureFlags::GATHER);
    let has_derivatives = flags.contains(TextureFlags::DERIVATIVES);
    let int_coords = flags.contains(TextureFlags::INT_COORDS);
    let has_lod_bias = flags.contains(TextureFlags::LOD_BIAS);
    let has_lod_level = flags.contains(TextureFlags::LOD_LEVEL);
    let is_array = (sampler_type.bits() & SamplerType::ARRAY.bits()) != 0;
    let is_multisample = (sampler_type.bits() & SamplerType::MULTISAMPLE.bits()) != 0;
    let is_shadow = (sampler_type.bits() & SamplerType::SHADOW.bits()) != 0;
    let coords_count = sampler_type.dimensions() as usize;
    let is_indexed = resource_manager.is_array_of_textures_or_images(set, binding, false);
    let coords_index = texture_coords_start_index(resource_manager, tex_op, false);

    let offsets_count = if has_offsets {
        coords_count * 4
    } else if has_offset {
        coords_count
    } else {
        0
    };

    // Collect source operands and separate offsets from the rest.
    let total_sources = tex_op.op.sources.len();
    let all_sources: Vec<Operand> = tex_op.op.sources.clone();
    let dests: Vec<Operand> = tex_op.op.dests.clone();

    let mut copy_count = coords_index;
    let lod_sources: Vec<Operand> = all_sources[..copy_count + coords_count].to_vec();
    copy_count += coords_count;
    if is_array {
        copy_count += 1;
    }
    if is_shadow {
        copy_count += 1;
    }
    let mut lod_source = LodSource::Implicit;
    if has_derivatives {
        let derivatives = all_sources[copy_count..copy_count + coords_count * 2].to_vec();
        lod_source = LodSource::Derivatives(derivatives);
        copy_count += coords_count * 2;
    }
    if is_multisample || has_lod_level {
        if has_lod_level {
            lod_source = LodSource::Level(all_sources[copy_count]);
        }
        copy_count += 1;
    }

    let mut sources: Vec<Operand> = Vec::with_capacity(total_sources - offsets_count);
    let mut offsets: Vec<Operand> = Vec::with_capacity(offsets_count);
    let mut src_idx = 0;
    for _ in 0..copy_count {
        sources.push(all_sources[src_idx]);
        src_idx += 1;
    }
    let mut are_all_offsets_constant = true;
    for _ in 0..offsets_count {
        let off = all_sources[src_idx];
        are_all_offsets_constant &= off.op_type == OperandType::Constant;
        offsets.push(off);
        src_idx += 1;
    }

    if !needs_offsets_emulation && are_all_offsets_constant {
        return idx;
    }

    if has_lod_bias {
        if matches!(lod_source, LodSource::Implicit) {
            lod_source = LodSource::Bias(all_sources[src_idx]);
        }
        sources.push(all_sources[src_idx]);
        src_idx += 1;
    }
    if is_gather && !is_shadow {
        sources.push(all_sources[src_idx]);
        src_idx += 1;
    }
    // Copy any remaining sources.
    while src_idx < total_sources {
        sources.push(all_sources[src_idx]);
        src_idx += 1;
    }

    let bindless_handle = if is_bindless || is_indexed {
        Some(sources[0])
    } else {
        None
    };

    let mut cur = idx;

    if is_gather && has_offsets {
        let tex_sizes = insert_texture_base_size(
            block,
            &mut cur,
            sampler_type,
            format,
            flags,
            set,
            binding,
            bindless_handle,
            coords_count,
        );

        let mut dest_index = 0;
        for comp_index in 0..4u32 {
            #[allow(clippy::cast_sign_loss)]
            if ((component_index as u32 >> comp_index) & 1) == 0 {
                continue;
            }

            let mut new_sources = sources.clone();

            for index in 0..coords_count {
                let offset_var = emitter_context::local();
                let int_offset = offsets[index + comp_index as usize * coords_count];
                let i2f_off = generate_i2f(block, &mut cur, int_offset);
                let i2f_sz = generate_i2f(block, &mut cur, tex_sizes[index]);

                block.operations.insert(
                    cur,
                    IrNode::Op(Operation::new(
                        Instruction::FP32 | Instruction::DIVIDE,
                        0,
                        vec![offset_var],
                        vec![i2f_off, i2f_sz],
                    )),
                );
                cur += 1;

                let coord_plus_offset = emitter_context::local();
                block.operations.insert(
                    cur,
                    IrNode::Op(Operation::new(
                        Instruction::FP32 | Instruction::ADD,
                        0,
                        vec![coord_plus_offset],
                        vec![new_sources[coords_index + index], offset_var],
                    )),
                );
                cur += 1;
                new_sources[coords_index + index] = coord_plus_offset;
            }

            let mut new_tex_op = TextureOperation::new(
                Instruction::TEXTURE_SAMPLE,
                sampler_type,
                format,
                flags & !(TextureFlags::OFFSET | TextureFlags::OFFSETS),
                set,
                binding,
                1 << 3, // W component: i=0, j=0
                vec![dests[dest_index]],
                new_sources.clone(),
            );
            new_tex_op.sampler_set = sampler_set;
            new_tex_op.sampler_binding = sampler_binding;
            dest_index += 1;

            block
                .operations
                .insert(cur, IrNode::TextureOp(Box::new(new_tex_op)));
            cur += 1;
        }
    } else {
        if int_coords {
            for index in 0..coords_count {
                let coord_plus_offset = emitter_context::local();
                block.operations.insert(
                    cur,
                    IrNode::Op(Operation::new(
                        Instruction::ADD,
                        0,
                        vec![coord_plus_offset],
                        vec![sources[coords_index + index], offsets[index]],
                    )),
                );
                cur += 1;
                sources[coords_index + index] = coord_plus_offset;
            }
        } else {
            let tex_sizes = if is_gather {
                insert_texture_base_size(
                    block,
                    &mut cur,
                    sampler_type,
                    format,
                    flags,
                    set,
                    binding,
                    bindless_handle,
                    coords_count,
                )
            } else {
                insert_texture_lod(
                    block,
                    &mut cur,
                    sampler_type,
                    format,
                    flags,
                    set,
                    binding,
                    sampler_set,
                    sampler_binding,
                    &lod_sources,
                    &lod_source,
                    bindless_handle,
                    coords_count,
                    stage,
                )
            };

            for index in 0..coords_count {
                let offset_var = emitter_context::local();
                let i2f_off = generate_i2f(block, &mut cur, offsets[index]);
                let i2f_sz = generate_i2f(block, &mut cur, tex_sizes[index]);

                block.operations.insert(
                    cur,
                    IrNode::Op(Operation::new(
                        Instruction::FP32 | Instruction::DIVIDE,
                        0,
                        vec![offset_var],
                        vec![i2f_off, i2f_sz],
                    )),
                );
                cur += 1;

                let coord_plus_offset = emitter_context::local();
                block.operations.insert(
                    cur,
                    IrNode::Op(Operation::new(
                        Instruction::FP32 | Instruction::ADD,
                        0,
                        vec![coord_plus_offset],
                        vec![sources[coords_index + index], offset_var],
                    )),
                );
                cur += 1;
                sources[coords_index + index] = coord_plus_offset;
            }
        }

        let mut new_tex_op = TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            sampler_type,
            format,
            flags & !(TextureFlags::OFFSET | TextureFlags::OFFSETS),
            set,
            binding,
            component_index,
            dests,
            sources,
        );
        new_tex_op.sampler_set = sampler_set;
        new_tex_op.sampler_binding = sampler_binding;

        block
            .operations
            .insert(cur, IrNode::TextureOp(Box::new(new_tex_op)));
        cur += 1;
    }

    // Remove the original texture op (now at `cur`).
    block.operations.remove(cur);

    // Return position of the last inserted node.
    cur.saturating_sub(1)
}

// ---------------------------------------------------------------------------
// InsertSnormNormalization
// ---------------------------------------------------------------------------

/// Normalises SNORM reads by converting integer results to FP and dividing
/// by the max positive value. Returns the current index.
fn insert_snorm_normalization(
    resource_manager: &ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    idx: usize,
) -> usize {
    let tex_op = blocks[blk_index].operations[idx].as_texture_op().unwrap();
    if tex_op.flags.contains(TextureFlags::BINDLESS) {
        return idx;
    }
    let binding = tex_op.binding;

    let Some((cbuf_slot, handle)) =
        resource_manager.try_get_cbuf_slot_and_handle_for_texture(binding)
    else {
        return idx;
    };

    let format = gpu_accessor.query_texture_format(handle, cbuf_slot);

    let max_positive: i32 = match format {
        TextureFormat::R8Snorm | TextureFormat::R8G8Snorm | TextureFormat::R8G8B8A8Snorm => {
            i32::from(i8::MAX)
        }
        TextureFormat::R16Snorm | TextureFormat::R16G16Snorm | TextureFormat::R16G16B16A16Snorm => {
            i32::from(i16::MAX)
        }
        _ => 0,
    };

    if max_positive == 0 {
        return idx;
    }

    let dests: Vec<Operand> = blocks[blk_index].operations[idx]
        .as_texture_op()
        .unwrap()
        .op
        .dests
        .clone();

    let mut after = idx;
    for dest in &dests {
        let conv_dest = emitter_context::local();
        let norm_dest = emitter_context::local();

        // Replace downstream uses of `dest` across all basic blocks before
        // inserting the conversion (same as C#: replace uses first).
        replace_uses_in_blocks(blocks, blk_index, after + 1, *dest, norm_dest);

        after += 1;
        blocks[blk_index].operations.insert(
            after,
            IrNode::Op(Operation::new(
                Instruction::CONVERT_S32_TO_FP32,
                0,
                vec![conv_dest],
                vec![*dest],
            )),
        );

        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0_f32 / max_positive as f32;

        after += 1;
        blocks[blk_index].operations.insert(
            after,
            IrNode::Op(Operation::new(
                Instruction::FP32 | Instruction::MULTIPLY,
                0,
                vec![norm_dest],
                vec![conv_dest, Operand::const_f(scale)],
            )),
        );
    }

    idx
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Inserts an operation before `cur`, increments `cur`, and returns the result operand.
fn generate_op(
    block: &mut BasicBlock,
    cur: &mut usize,
    inst: Instruction,
    sources: Vec<Operand>,
) -> Operand {
    let res = emitter_context::local();
    block.operations.insert(
        *cur,
        IrNode::Op(Operation::new(inst, 0, vec![res], sources)),
    );
    *cur += 1;
    res
}

/// Inserts `ConvertS32ToFP32` before `cur`, increments `cur`, and returns
/// the result operand.
fn generate_i2f(block: &mut BasicBlock, cur: &mut usize, value: Operand) -> Operand {
    let res = emitter_context::local();
    block.operations.insert(
        *cur,
        IrNode::Op(Operation::new(
            Instruction::CONVERT_S32_TO_FP32,
            0,
            vec![res],
            vec![value],
        )),
    );
    *cur += 1;
    res
}

/// Inserts `ConvertFP32ToS32` before `cur`, increments `cur`, and returns
/// the result operand.
fn generate_f2i(block: &mut BasicBlock, cur: &mut usize, value: Operand) -> Operand {
    let res = emitter_context::local();
    block.operations.insert(
        *cur,
        IrNode::Op(Operation::new(
            Instruction::CONVERT_FP32_TO_S32,
            0,
            vec![res],
            vec![value],
        )),
    );
    *cur += 1;
    res
}

/// Inserts `TextureQuerySize` per coordinate for the base texture size.
#[allow(clippy::too_many_arguments)]
fn insert_texture_base_size(
    block: &mut BasicBlock,
    cur: &mut usize,
    sampler_type: SamplerType,
    format: crate::enums::TextureFormat,
    flags: TextureFlags,
    set: i32,
    binding: i32,
    bindless_handle: Option<Operand>,
    coords_count: usize,
) -> Vec<Operand> {
    let mut tex_sizes = Vec::with_capacity(coords_count);
    for index in 0..coords_count {
        let size_var = emitter_context::local();
        let sources = bindless_handle.map_or_else(
            || vec![Operand::constant(0)],
            |h| vec![h, Operand::constant(0)],
        );

        block.operations.insert(
            *cur,
            IrNode::TextureOp(Box::new(TextureOperation::new(
                Instruction::TEXTURE_QUERY_SIZE,
                sampler_type,
                format,
                flags,
                set,
                binding,
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                {
                    index as i32
                },
                vec![size_var],
                sources,
            ))),
        );
        *cur += 1;
        tex_sizes.push(size_var);
    }
    tex_sizes
}

/// Where the level of detail of a texture sample comes from.
enum LodSource {
    /// Implicit derivatives.
    Implicit,
    /// Implicit derivatives, with a bias that is added to the level.
    Bias(Operand),
    /// The level itself.
    Level(Operand),
    /// Explicit derivatives, first all of X, then all of Y.
    Derivatives(Vec<Operand>),
}

/// Inserts the calculation of the texture size per coordinate, for the level that is
/// accessed by a sample with the given `lod_source`.
#[allow(clippy::too_many_arguments)]
fn insert_texture_lod(
    block: &mut BasicBlock,
    cur: &mut usize,
    sampler_type: SamplerType,
    format: crate::enums::TextureFormat,
    flags: TextureFlags,
    set: i32,
    binding: i32,
    sampler_set: i32,
    sampler_binding: i32,
    lod_sources: &[Operand],
    lod_source: &LodSource,
    bindless_handle: Option<Operand>,
    coords_count: usize,
    stage: ShaderStage,
) -> Vec<Operand> {
    if matches!(lod_source, LodSource::Implicit) {
        return insert_texture_implicit_lod(
            block,
            cur,
            sampler_type,
            format,
            flags,
            set,
            binding,
            sampler_set,
            sampler_binding,
            lod_sources,
            bindless_handle,
            coords_count,
            stage,
        );
    }

    let base_sizes = insert_texture_base_size(
        block,
        cur,
        sampler_type,
        format,
        flags,
        set,
        binding,
        bindless_handle,
        coords_count,
    );

    let lod = match lod_source {
        LodSource::Bias(bias) if stage == ShaderStage::Fragment => {
            // The second component is not clamped yet, as the bias is added before that.
            let lod_var = emitter_context::local();
            let mut lod_op = TextureOperation::new(
                Instruction::LOD,
                sampler_type,
                format,
                flags,
                set,
                binding,
                1,
                vec![lod_var],
                lod_sources.to_vec(),
            );
            lod_op.sampler_set = sampler_set;
            lod_op.sampler_binding = sampler_binding;
            block
                .operations
                .insert(*cur, IrNode::TextureOp(Box::new(lod_op)));
            *cur += 1;
            let inst = Instruction::FP32 | Instruction::ADD;
            generate_op(block, cur, inst, vec![lod_var, *bias])
        }
        // Without implicit derivatives, the bias is used as the level.
        LodSource::Level(level) | LodSource::Bias(level) => *level,
        LodSource::Derivatives(derivatives) => {
            insert_lod_of_derivatives(block, cur, derivatives, &base_sizes)
        }
        LodSource::Implicit => unreachable!(),
    };

    if lod.op_type == OperandType::Constant && lod.as_float() < 1.0 {
        return base_sizes;
    }

    // The size of a level that does not exist is undefined when queried, so calculate it.
    let lod = generate_op(
        block,
        cur,
        Instruction::FP32 | Instruction::CLAMP,
        vec![lod, Operand::const_f(0.0), Operand::const_f(MAX_LOD)],
    );
    let mut level = generate_f2i(block, cur, lod);
    if !sampler_type.is_multisample()
        && sampler_type.base_type() != SamplerType::TEXTURE_BUFFER.bits()
    {
        // Clamp to the mip levels actually present in the bound image view
        // (`OpImageQueryLevels - 1`) so an explicit LOD past the view's mip
        // range (e.g. LOD 4 on a single-mip texture) computes offsets against
        // the level Vulkan actually selects.
        let levels_var = emitter_context::local();
        let levels_sources = bindless_handle.map_or_else(
            || vec![Operand::constant(0)],
            |h| vec![h, Operand::constant(0)],
        );
        block.operations.insert(
            *cur,
            IrNode::TextureOp(Box::new(TextureOperation::new(
                Instruction::TEXTURE_QUERY_SIZE,
                sampler_type,
                format,
                flags,
                set,
                binding,
                3,
                vec![levels_var],
                levels_sources,
            ))),
        );
        *cur += 1;
        let max_level = generate_op(
            block,
            cur,
            Instruction::SUBTRACT,
            vec![levels_var, Operand::constant(1)],
        );
        let max_level = generate_op(
            block,
            cur,
            Instruction::MAXIMUM,
            vec![max_level, Operand::constant(0)],
        );
        level = generate_op(block, cur, Instruction::MINIMUM, vec![level, max_level]);
    }
    let level_size = |size| {
        let sources = vec![size, level];
        let size = generate_op(block, cur, Instruction::SHIFT_RIGHT_S32, sources);
        let sources = vec![size, Operand::constant(1)];
        generate_op(block, cur, Instruction::MAXIMUM, sources)
    };
    base_sizes.into_iter().map(level_size).collect()
}

/// Inserts the calculation of the level of detail from explicit derivatives of the
/// normalized coordinates: `log2(max(length(dx * size), length(dy * size)))`.
fn insert_lod_of_derivatives(
    block: &mut BasicBlock,
    cur: &mut usize,
    derivatives: &[Operand],
    base_sizes: &[Operand],
) -> Operand {
    let mul = Instruction::FP32 | Instruction::MULTIPLY;
    let add = Instruction::FP32 | Instruction::ADD;
    let sizes: Vec<Operand> = base_sizes
        .iter()
        .map(|&size| generate_i2f(block, cur, size))
        .collect();

    let mut squared_lengths = Vec::with_capacity(2);
    for derivative in derivatives.chunks_exact(sizes.len()) {
        let mut sum = None;
        for (&component, &size) in derivative.iter().zip(&sizes) {
            let texels = generate_op(block, cur, mul, vec![component, size]);
            let squared = generate_op(block, cur, mul, vec![texels, texels]);
            sum = Some(sum.map_or(squared, |sum| {
                generate_op(block, cur, add, vec![sum, squared])
            }));
        }
        squared_lengths.extend(sum);
    }

    let max = Instruction::FP32 | Instruction::MAXIMUM;
    let max = generate_op(block, cur, max, squared_lengths);
    let log2 = Instruction::FP32 | Instruction::LOGARITHM_B2;
    let log2 = generate_op(block, cur, log2, vec![max]);
    // Half of the logarithm is the logarithm of the square root.
    generate_op(block, cur, mul, vec![log2, Operand::const_f(0.5)])
}

/// Inserts LOD query + `TextureQuerySize` per coordinate using the LOD.
#[allow(clippy::too_many_arguments)]
fn insert_texture_implicit_lod(
    block: &mut BasicBlock,
    cur: &mut usize,
    sampler_type: SamplerType,
    format: crate::enums::TextureFormat,
    flags: TextureFlags,
    set: i32,
    binding: i32,
    sampler_set: i32,
    sampler_binding: i32,
    lod_sources: &[Operand],
    bindless_handle: Option<Operand>,
    coords_count: usize,
    stage: ShaderStage,
) -> Vec<Operand> {
    let lod = if stage == ShaderStage::Fragment {
        let lod_var = emitter_context::local();
        let mut lod_op = TextureOperation::new(
            Instruction::LOD,
            sampler_type,
            format,
            flags,
            set,
            binding,
            0,
            vec![lod_var],
            lod_sources.to_vec(),
        );
        lod_op.sampler_set = sampler_set;
        lod_op.sampler_binding = sampler_binding;
        block
            .operations
            .insert(*cur, IrNode::TextureOp(Box::new(lod_op)));
        *cur += 1;
        lod_var
    } else {
        Operand::constant(0)
    };

    let mut tex_sizes = Vec::with_capacity(coords_count);
    for index in 0..coords_count {
        let size_var = emitter_context::local();
        let f2i_lod = generate_f2i(block, cur, lod);

        let sources = bindless_handle.map_or_else(|| vec![f2i_lod], |h| vec![h, f2i_lod]);

        block.operations.insert(
            *cur,
            IrNode::TextureOp(Box::new(TextureOperation::new(
                Instruction::TEXTURE_QUERY_SIZE,
                sampler_type,
                format,
                flags,
                set,
                binding,
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                {
                    index as i32
                },
                vec![size_var],
                sources,
            ))),
        );
        *cur += 1;
        tex_sizes.push(size_var);
    }
    tex_sizes
}

/// Replaces all uses of `old_operand` with `new_operand` across all basic
/// blocks in `blocks` (starting from `start_idx` in `def_blk_index`, and from
/// operation 0 in every other block). Simulates C# `dest.UseOps`.
fn replace_uses_in_blocks(
    blocks: &mut [BasicBlock],
    def_blk_index: usize,
    start_idx: usize,
    old_operand: Operand,
    new_operand: Operand,
) {
    for (idx, block) in blocks.iter_mut().enumerate() {
        let from = if idx == def_blk_index { start_idx } else { 0 };
        replace_uses_after(block, from, old_operand, new_operand);
    }
}

/// Replaces all uses of `old_operand` with `new_operand` in operations
/// starting from `start_idx` in the block.
fn replace_uses_after(
    block: &mut BasicBlock,
    start_idx: usize,
    old_operand: Operand,
    new_operand: Operand,
) {
    for op_idx in start_idx..block.operations.len() {
        let node = &mut block.operations[op_idx];
        match node {
            IrNode::Op(op) => {
                for src_idx in 0..op.sources.len() {
                    if op.sources[src_idx].op_type == old_operand.op_type
                        && op.sources[src_idx].value == old_operand.value
                    {
                        op.sources[src_idx] = new_operand;
                    }
                }
            }
            IrNode::TextureOp(tex_op) => {
                for src_idx in 0..tex_op.op.sources.len() {
                    if tex_op.op.sources[src_idx].op_type == old_operand.op_type
                        && tex_op.op.sources[src_idx].value == old_operand.value
                    {
                        tex_op.op.sources[src_idx] = new_operand;
                    }
                }
            }
            IrNode::Phi(phi) => {
                for src_idx in 0..phi.sources_count() {
                    if phi.source(src_idx).op_type == old_operand.op_type
                        && phi.source(src_idx).value == old_operand.value
                    {
                        phi.set_source(src_idx, new_operand);
                    }
                }
            }
            IrNode::Comment(_) => {}
        }
    }
}

/// Returns `true` for image instructions that support scaling.
const fn is_image_instruction_with_scale(inst: Instruction) -> bool {
    inst.bits() == Instruction::IMAGE_LOAD.bits()
}

/// Returns `true` if the sampler type supports render scale.
fn type_supports_scale(sampler_type: SamplerType) -> bool {
    SamplerType::from_bits(sampler_type.bits() & SamplerType::MASK) == SamplerType::TEXTURE_2D
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::descriptors::SetBindingPair;

    struct UnnormalizedGpuAccessor;

    impl GpuAccessor for UnnormalizedGpuAccessor {
        fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
            &[]
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }

        fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(0, 0)
        }

        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }

        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(1, 0)
        }

        fn query_texture_coord_normalized(&self, _handle: i32, _cbuf_slot: i32) -> bool {
            false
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
    fn unnormalized_2d_texture_sample_inserts_query_and_unscale_without_panicking() {
        let accessor = Arc::new(UnnormalizedGpuAccessor);
        let stage = ShaderStage::Fragment;
        let mut hfm = HelperFunctionManager::new(Vec::new(), stage);
        let mut rm = ResourceManager::new(stage, accessor.clone(), None);

        let pair = rm.get_texture_or_image_binding(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::NONE,
            0,
            8,
            1,
            false,
        );

        let dest = emitter_context::local();
        let coord_u = emitter_context::local();
        let coord_v = emitter_context::local();
        let tex_op = TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::NONE,
            pair.set_index,
            pair.binding,
            0,
            vec![dest],
            vec![coord_u, coord_v],
        );

        let mut block = BasicBlock::new();
        block.operations.push(IrNode::TextureOp(Box::new(tex_op)));

        run_pass(&mut hfm, &mut rm, accessor.as_ref(), &mut block, stage);

        // Expect per-axis: TextureQuerySize, Call(TextureSizeUnscale), ConvertS32ToFP32, Divide (x2) + TextureSample.
        assert_eq!(block.operations.len(), 9);
        assert_eq!(
            block.operations[0].as_texture_op().unwrap().op.inst,
            Instruction::TEXTURE_QUERY_SIZE
        );
        assert!(matches!(
            block.operations[1],
            IrNode::Op(ref op) if op.inst == Instruction::CALL
        ));
        assert_eq!(
            block.operations[4].as_texture_op().unwrap().op.inst,
            Instruction::TEXTURE_QUERY_SIZE
        );
        assert!(matches!(
            block.operations[5],
            IrNode::Op(ref op) if op.inst == Instruction::CALL
        ));
        assert_eq!(
            block.operations[8].as_texture_op().unwrap().op.inst,
            Instruction::TEXTURE_SAMPLE
        );
    }

    #[test]
    fn texture_size_unscale_replaces_uses_across_basic_blocks() {
        let accessor = Arc::new(UnnormalizedGpuAccessor);
        let stage = ShaderStage::Fragment;
        let mut hfm = HelperFunctionManager::new(Vec::new(), stage);
        let mut rm = ResourceManager::new(stage, accessor.clone(), None);

        let pair = rm.get_texture_or_image_binding(
            Instruction::TEXTURE_QUERY_SIZE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::NONE,
            0,
            8,
            1,
            false,
        );

        let queried_w = emitter_context::local();
        let query_op = TextureOperation::new(
            Instruction::TEXTURE_QUERY_SIZE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::NONE,
            pair.set_index,
            pair.binding,
            0,
            vec![queried_w],
            vec![Operand::constant(0)],
        );

        let mut blk0 = BasicBlock::new();
        blk0.operations.push(IrNode::TextureOp(Box::new(query_op)));

        let used_in_blk1 = emitter_context::local();
        let mut blk1 = BasicBlock::new();
        blk1.operations.push(IrNode::Op(Operation::new(
            Instruction::CONVERT_S32_TO_FP32,
            0,
            vec![used_in_blk1],
            vec![queried_w],
        )));

        let mut blocks = vec![blk0, blk1];
        run_pass_blocks(&mut hfm, &mut rm, accessor.as_ref(), &mut blocks, stage);

        let call_op = blocks[0].operations[1].as_operation().unwrap();
        assert_eq!(call_op.inst, Instruction::CALL);
        let unscaled = call_op.dests[0];
        assert_ne!(unscaled, queried_w);
        assert_eq!(
            blocks[1].operations[0].as_operation().unwrap().sources[0],
            unscaled
        );
    }

    struct GatherBiasGpuAccessor {
        precision: i32,
    }

    impl GpuAccessor for GatherBiasGpuAccessor {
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

        fn query_host_gather_bias_precision(&self) -> i32 {
            self.precision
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
    fn gather_bias_reuses_per_block_queries_and_multiplies_by_inv_scale() {
        let accessor = Arc::new(GatherBiasGpuAccessor { precision: 8 });
        let stage = ShaderStage::Fragment;
        let mut hfm = HelperFunctionManager::new(Vec::new(), stage);
        let mut rm = ResourceManager::new(stage, accessor.clone(), None);

        let pair = rm.get_texture_or_image_binding(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::GATHER,
            0,
            8,
            1,
            false,
        );

        let mut block = BasicBlock::new();
        for _ in 0..2 {
            let dest = emitter_context::local();
            let u = emitter_context::local();
            let v = emitter_context::local();
            let tex_op = TextureOperation::new(
                Instruction::TEXTURE_SAMPLE,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                TextureFlags::GATHER,
                pair.set_index,
                pair.binding,
                0xF,
                vec![dest],
                vec![u, v, Operand::constant(0)],
            );
            block.operations.push(IrNode::TextureOp(Box::new(tex_op)));
        }

        run_pass(&mut hfm, &mut rm, accessor.as_ref(), &mut block, stage);

        let query_count = block
            .operations
            .iter()
            .filter(|n| {
                n.as_texture_op()
                    .is_some_and(|t| t.op.inst == Instruction::TEXTURE_QUERY_SIZE)
            })
            .count();
        let div_count = block
            .operations
            .iter()
            .filter(|n| {
                n.as_operation()
                    .is_some_and(|op| op.inst == (Instruction::FP32 | Instruction::DIVIDE))
            })
            .count();
        let mul_inv_scale_count = block
            .operations
            .iter()
            .filter(|n| {
                n.as_operation().is_some_and(|op| {
                    op.inst == (Instruction::FP32 | Instruction::MULTIPLY)
                        && op.sources.get(1) == Some(&Operand::const_f(1.0_f32 / 512.0))
                })
            })
            .count();
        let add_count = block
            .operations
            .iter()
            .filter(|n| {
                n.as_operation()
                    .is_some_and(|op| op.inst == (Instruction::FP32 | Instruction::ADD))
            })
            .count();

        // Two 2D gathers on the same texture in one block share one set of
        // per-axis queries + `FDiv(1.0, i2f)` + `FMul(inv_size, 1/512)`.
        assert_eq!(query_count, 2);
        assert_eq!(div_count, 2);
        assert_eq!(mul_inv_scale_count, 2);
        assert_eq!(add_count, 4);
    }

    /// Accessor for a host that only supports constant texture offsets.
    struct ConstOffsetGpuAccessor;

    impl GpuAccessor for ConstOffsetGpuAccessor {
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

        fn query_host_supports_non_constant_texture_offset(&self) -> bool {
            false
        }

        fn query_host_supports_texture_gather_offsets(&self) -> bool {
            false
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

    /// Lowers a single sample on a host that only supports constant offsets.
    fn lower_offsets(
        stage: ShaderStage,
        sampler_type: SamplerType,
        flags: TextureFlags,
        dests: &[Operand],
        sources: &[Operand],
    ) -> Vec<IrNode> {
        let accessor = Arc::new(ConstOffsetGpuAccessor);
        let mut hfm = HelperFunctionManager::new(Vec::new(), stage);
        let mut rm = ResourceManager::new(stage, accessor.clone(), None);
        let inst = Instruction::TEXTURE_SAMPLE;
        let format = TextureFormat::Unknown;
        let pair =
            rm.get_texture_or_image_binding(inst, sampler_type, format, flags, 0, 8, 1, false);
        let mut block = BasicBlock::new();
        block.append(IrNode::TextureOp(Box::new(TextureOperation::new(
            inst,
            sampler_type,
            format,
            flags,
            pair.set_index,
            pair.binding,
            (1 << dests.len()) - 1,
            dests.to_vec(),
            sources.to_vec(),
        ))));
        run_pass(&mut hfm, &mut rm, accessor.as_ref(), &mut block, stage);
        block.operations
    }

    fn locals<const COUNT: usize>() -> [Operand; COUNT] {
        [(); COUNT].map(|()| emitter_context::local())
    }

    fn find_texture_ops(nodes: &[IrNode], inst: Instruction) -> Vec<&TextureOperation> {
        let tex_ops = nodes.iter().filter_map(IrNode::as_texture_op);
        tex_ops.filter(|tex_op| tex_op.op.inst == inst).collect()
    }

    /// Returns all values that `value` is calculated from.
    fn leaves(nodes: &[IrNode], value: Operand) -> Vec<Operand> {
        let Some(node) = nodes.iter().find(|node| node.dest() == Some(&value)) else {
            return vec![value];
        };
        let sources = match node {
            IrNode::TextureOp(tex_op) => &tex_op.op.sources,
            node => &node.as_operation().unwrap().sources,
        };
        let leaves = sources.iter().flat_map(|&source| leaves(nodes, source));
        leaves.collect()
    }

    #[test]
    fn shadow_gathers_with_four_offsets_are_split() {
        let coords: [_; 2] = locals();
        let [layer, depth] = locals();
        let offsets: [_; 8] = locals();
        for is_array in [false, true] {
            let mut sampler_type = SamplerType::TEXTURE_2D | SamplerType::SHADOW;
            let mut sources = coords.to_vec();
            if is_array {
                sampler_type = sampler_type | SamplerType::ARRAY;
                sources.push(layer);
            }
            sources.push(depth);
            let trailing = sources[2..].to_vec();
            sources.extend(offsets);
            let dests: [_; 4] = locals();
            let nodes = lower_offsets(
                ShaderStage::Fragment,
                sampler_type,
                TextureFlags::GATHER | TextureFlags::OFFSETS,
                &dests,
                &sources,
            );

            let gathers = find_texture_ops(&nodes, Instruction::TEXTURE_SAMPLE);
            assert_eq!(gathers.len(), 4);
            for (index, gather) in gathers.into_iter().enumerate() {
                assert_eq!(gather.flags, TextureFlags::GATHER);
                assert_eq!(gather.op.dests, [dests[index]]);
                assert_eq!(gather.op.index, 1 << 3);
                assert_eq!(gather.op.sources[2..], trailing);
                for axis in 0..2 {
                    let leaves = leaves(&nodes, gather.op.sources[axis]);
                    assert!(leaves.contains(&coords[axis]));
                    let used = offsets.iter().filter(|offset| leaves.contains(offset));
                    assert_eq!(used.collect::<Vec<_>>(), [&offsets[index * 2 + axis]]);
                }
            }
        }
    }

    #[test]
    fn offsets_are_relative_to_the_accessed_level() {
        let coords: [_; 2] = locals();
        let offset: [_; 2] = locals();
        let lod: [_; 1] = locals();
        let derivatives: [_; 4] = locals();
        for stage in [ShaderStage::Fragment, ShaderStage::Compute] {
            for (flag, lod_sources) in [
                (TextureFlags::NONE, &[][..]),
                (TextureFlags::LOD_LEVEL, &lod[..]),
                (TextureFlags::LOD_BIAS, &lod[..]),
                (TextureFlags::DERIVATIVES, &derivatives[..]),
            ] {
                let sources = if flag == TextureFlags::LOD_BIAS {
                    [&coords[..], &offset, lod_sources].concat()
                } else {
                    [&coords[..], lod_sources, &offset].concat()
                };
                let nodes = lower_offsets(
                    stage,
                    SamplerType::TEXTURE_2D,
                    flag | TextureFlags::OFFSET,
                    &locals::<1>(),
                    &sources,
                );

                let sample = find_texture_ops(&nodes, Instruction::TEXTURE_SAMPLE)[0];
                assert_eq!(sample.flags, flag);
                assert_eq!(sample.op.sources[2..], *lod_sources);
                for axis in 0..2 {
                    let leaves = leaves(&nodes, sample.op.sources[axis]);
                    assert!(leaves.contains(&offset[axis]));
                    for source in lod_sources {
                        assert!(leaves.contains(source), "{stage:?} {flag:?}");
                    }
                }
                let uses_implicit_lod = stage == ShaderStage::Fragment
                    && matches!(flag, TextureFlags::NONE | TextureFlags::LOD_BIAS);
                let queries = find_texture_ops(&nodes, Instruction::LOD);
                assert_eq!(queries.len(), usize::from(uses_implicit_lod));
            }
        }
    }

    #[test]
    fn offsets_of_the_base_level_use_the_base_size() {
        let level = Operand::const_f(0.0);
        let [u, v, offset_u, offset_v] = locals();
        let nodes = lower_offsets(
            ShaderStage::Fragment,
            SamplerType::TEXTURE_2D,
            TextureFlags::LOD_LEVEL | TextureFlags::OFFSET,
            &locals::<1>(),
            &[u, v, level, offset_u, offset_v],
        );
        assert!(find_texture_ops(&nodes, Instruction::LOD).is_empty());
        for query in find_texture_ops(&nodes, Instruction::TEXTURE_QUERY_SIZE) {
            assert_eq!(query.op.sources, [Operand::constant(0)]);
        }
        let operations = nodes.iter().filter_map(IrNode::as_operation);
        let mut shifts = operations.filter(|op| op.inst == Instruction::SHIFT_RIGHT_S32);
        assert!(shifts.next().is_none());
    }

    #[test]
    fn explicit_lod_offsets_clamp_level_to_available_mip_levels() {
        let level = Operand::const_f(4.0);
        let [u, v, offset_u, offset_v] = locals();
        let nodes = lower_offsets(
            ShaderStage::Fragment,
            SamplerType::TEXTURE_2D,
            TextureFlags::LOD_LEVEL | TextureFlags::OFFSET,
            &locals::<1>(),
            &[u, v, level, offset_u, offset_v],
        );
        let level_queries: Vec<_> = find_texture_ops(&nodes, Instruction::TEXTURE_QUERY_SIZE)
            .into_iter()
            .filter(|q| q.op.index == 3)
            .collect();
        assert_eq!(level_queries.len(), 1);
        let levels_dest = level_queries[0].op.dests[0];

        // Verify `max_level = max(levels - 1, 0)` feeds `min(level, max_level)`
        // and that clamped level is used by every `SHIFT_RIGHT_S32` mip-size calculation.
        let sub_dest = nodes
            .iter()
            .filter_map(IrNode::as_operation)
            .find(|op| op.inst == Instruction::SUBTRACT && op.sources.contains(&levels_dest))
            .expect("SUBTRACT(levels, 1)")
            .dests[0];
        let max_dest = nodes
            .iter()
            .filter_map(IrNode::as_operation)
            .find(|op| op.inst == Instruction::MAXIMUM && op.sources.contains(&sub_dest))
            .expect("MAXIMUM(levels - 1, 0)")
            .dests[0];
        let clamped_level = nodes
            .iter()
            .filter_map(IrNode::as_operation)
            .find(|op| op.inst == Instruction::MINIMUM && op.sources.contains(&max_dest))
            .expect("MINIMUM(level, max_level)")
            .dests[0];
        let shifts: Vec<_> = nodes
            .iter()
            .filter_map(IrNode::as_operation)
            .filter(|op| op.inst == Instruction::SHIFT_RIGHT_S32)
            .collect();
        assert_eq!(shifts.len(), 2);
        for shift in shifts {
            assert_eq!(shift.sources[1], clamped_level);
        }
    }
}
