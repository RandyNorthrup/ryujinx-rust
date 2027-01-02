// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Transform pass orchestrator.
//!
//! Runs all transform passes in the correct order over the shader IR.
//! Each pass is gated by an `is_enabled` check that mirrors the C#
//! `ITransformPass.IsEnabled` static method.

use crate::enums::ShaderStage;
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::target::TargetLanguage;
use crate::translation::transform_context::TransformContext;
use crate::translation::transforms::{
    constant_bank_select, draw_parameters_replace, force_precise_enable, geometry_to_compute,
    hmma_pass, shared_atomic_signed_cas, shared_store_small_int_cas, shuffle_pass, texture_pass,
    vector_component_select, vertex_to_compute,
};

/// Runs all enabled transform passes over the shader IR in `ctx`.
///
/// Passes are executed in the same order as the C# `TransformPasses.RunPass`.
pub fn run_pass(ctx: &mut TransformContext<'_>) {
    let stage = ctx.stage;
    let target_language = ctx.target_language;
    let used_features = *ctx.used_features;

    // DrawParametersReplace: vertex stage only.
    if stage == ShaderStage::Vertex {
        for blk_index in 0..ctx.blocks.len() {
            let flags =
                draw_parameters_replace::run_pass(ctx.gpu_accessor, &mut ctx.blocks[blk_index]);
            *ctx.used_features |= flags;
        }
    }

    // ForcePreciseEnable: always enabled.
    if force_precise_enable::is_enabled(ctx.gpu_accessor, stage, target_language, used_features) {
        for blk_index in 0..ctx.blocks.len() {
            force_precise_enable::run_pass(&mut ctx.blocks[blk_index]);
        }
    }

    // ConstantBankSelect: loads from constant buffers with a dynamic slot.
    if constant_bank_select::is_enabled(ctx.gpu_accessor) {
        constant_bank_select::run_pass(ctx.hfm, ctx.resource_manager, ctx.blocks);
    }

    // VectorComponentSelect: vector-indexing-bug workaround.
    if vector_component_select::is_enabled(ctx.gpu_accessor, stage, target_language, used_features)
    {
        for blk_index in 0..ctx.blocks.len() {
            vector_component_select::run_pass(ctx.resource_manager, &mut ctx.blocks[blk_index]);
        }
    }

    // TexturePass: always enabled.
    if texture_pass::is_enabled(ctx.gpu_accessor, stage, target_language, used_features) {
        texture_pass::run_pass_blocks(
            ctx.hfm,
            ctx.resource_manager,
            ctx.gpu_accessor,
            ctx.blocks,
            stage,
        );
    }

    // SharedStoreSmallIntCas: compute + shared memory.
    if stage == ShaderStage::Compute && used_features.contains(FeatureFlags::SHARED_MEMORY) {
        for blk_index in 0..ctx.blocks.len() {
            shared_store_small_int_cas::run_pass(ctx.hfm, &mut ctx.blocks[blk_index]);
        }
    }

    // SharedAtomicSignedCas: non-SPIRV, compute + shared memory.
    if target_language != TargetLanguage::Spirv
        && stage == ShaderStage::Compute
        && used_features.contains(FeatureFlags::SHARED_MEMORY)
    {
        for blk_index in 0..ctx.blocks.len() {
            shared_atomic_signed_cas::run_pass(ctx.hfm, &mut ctx.blocks[blk_index]);
        }
    }

    // HmmaPass: lower Ampere HMMA/IMMA warp-matrix ops to shared helpers.
    for blk_index in 0..ctx.blocks.len() {
        hmma_pass::run_pass(ctx.hfm, ctx.gpu_accessor, &mut ctx.blocks[blk_index]);
    }

    // ShufflePass: when shuffle operations present.
    if used_features.contains(FeatureFlags::SHUFFLE) {
        let use_quad_ops = shuffle_pass::can_use_quad_ops(ctx.gpu_accessor, stage, target_language);
        for blk_index in 0..ctx.blocks.len() {
            shuffle_pass::run_pass(
                ctx.hfm,
                ctx.gpu_accessor,
                &mut ctx.blocks[blk_index],
                use_quad_ops,
            );
        }
    }

    // VertexToCompute: rewrite vertex I/O for compute dispatch.
    if vertex_to_compute::is_enabled(ctx.gpu_accessor, stage, target_language, used_features) {
        for blk_index in 0..ctx.blocks.len() {
            vertex_to_compute::run_pass(
                ctx.definitions,
                ctx.resource_manager,
                ctx.gpu_accessor,
                &mut ctx.blocks[blk_index],
            );
        }
    }

    // GeometryToCompute: rewrite geometry I/O for compute dispatch.
    if geometry_to_compute::is_enabled(ctx.gpu_accessor, stage, target_language, used_features) {
        for blk_index in 0..ctx.blocks.len() {
            geometry_to_compute::run_pass(
                ctx.definitions,
                ctx.resource_manager,
                ctx.gpu_accessor,
                &mut ctx.blocks[blk_index],
            );
        }
    }
}
