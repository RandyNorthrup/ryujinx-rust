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

use std::collections::HashSet;

use crate::descriptors::SetBindingPair;
use crate::enums::{
    InputTopology, OutputTopology, ShaderStage, TessPatchType, TessSpacing, TextureUsageFlags,
};
use crate::ir::{Instruction, IoVariable, OperandType, StorageKind};
use crate::structured_ir::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use crate::structured_ir::definitions::IoDefinition;
use crate::structured_ir::helper_functions_mask::HelperFunctionsMask;
use crate::structured_ir::structured_program_info::StructuredProgramInfo;
use crate::translation::aggregate_type::AggregateType;
use crate::translation::target::TargetApi;

use super::bda::{self, BdaGlobalKind, BdaHelperControls};
use super::context::CodeGenContext;
use super::declarations;
use super::enum_conversion;
use super::single_return;

use spv_generator::spirv;

use crate::codegen::parameters::CodeGenParameters;

const NEEDS_INVOCATION_ID_MASK: HelperFunctionsMask = HelperFunctionsMask::SWIZZLE_ADD;

// Emitted calls of each kind of global memory helper above which it stays out of line,
// so pathological shaders do not explode driver compile times.

/// Limit for page walks.
const MAX_INLINE_BDA_WALKS: u32 = 256;
/// Limit for accesses that compare page numbers and may walk again.
const MAX_INLINE_BDA_ACCESS_CALLS: u32 = 256;
/// Limit for accesses to the address of a walk, which are little more than a load or store.
const MAX_INLINE_BDA_DIRECT_CALLS: u32 = 1024;
/// Same as [`MAX_INLINE_BDA_DIRECT_CALLS`], for shaders that also call matrix helpers.
const MAX_INLINE_BDA_DIRECT_CALLS_HMMA: u32 = 512;
/// Limit for sub-word stores, which loop around a compare-and-swap.
const MAX_INLINE_BDA_SUBWORD_STORES: u32 = 64;

/// Facts gathered from the AST before any SPIR-V is emitted.
#[derive(Default)]
#[allow(clippy::struct_excessive_bools)]
struct SpirvHints {
    /// Static `CALL` count per function index.
    call_counts: Vec<u32>,
    /// `GroupNonUniform*` capabilities required by the emitted instructions and
    /// built-ins. Declaring any other makes drivers treat the shader as subgroup
    /// size dependent (forced SIMD32 compute on Intel Xe).
    subgroup_caps: Vec<spirv::Capability>,
    /// Whether the shader writes memory that a storage-buffer load may alias.
    writes_buffers: bool,
    /// Storage buffer bindings written via `STORE` or `ATOMIC_*`.
    written_storage_buffers: HashSet<i32>,
    /// Set conservatively if a storage-buffer write has a non-constant binding.
    all_storage_buffers_written: bool,
    /// Storage image `(set, binding)` pairs written via `IMAGE_STORE` or `IMAGE_ATOMIC`.
    written_images: HashSet<SetBindingPair>,
    /// Storage image `(set, binding)` pairs read via `IMAGE_LOAD` or `IMAGE_ATOMIC`.
    read_images: HashSet<SetBindingPair>,
    /// Whether the shader emits any fragment shader interlock ops (`FSI_BEGIN`/`FSI_END`).
    uses_interlock: bool,
    /// Whether the shader emits any `DISCARD`.
    uses_discard: bool,
    /// Whether the shader emits any `DEMOTE`.
    uses_demote: bool,
    /// Whether the shader emits any packed half arithmetic (`HALF2_*`).
    uses_half2: bool,
}

impl SpirvHints {
    fn require_subgroup_cap(&mut self, cap: spirv::Capability) {
        if !self.subgroup_caps.contains(&cap) {
            self.subgroup_caps.push(cap);
        }
    }
}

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

    // Intel Windows `igc64.dll` corrupts the heap during pipeline creation when
    // a Geometry Shader `OpEntryPoint` (`main`) has multiple `OpReturn`s. Lower
    // any nested `RETURN`s in GS `main` to structured control flow with a single
    // unified `OpReturn` at the end of `main` (zero overhead when unnecessary).
    let mut lowered_gs_main = if parameters.definitions.stage == ShaderStage::Geometry
        && info
            .functions
            .first()
            .is_some_and(|f| single_return::needs_single_return_lowering(arena, f.main_block))
    {
        let mut lowered_info = info.clone();
        let mut lowered_arena = arena.clone();
        single_return::lower_geometry_main_single_return(
            &mut lowered_arena,
            &mut lowered_info.functions[0],
        );
        Some((lowered_info, lowered_arena))
    } else {
        None
    };
    let (info, arena) = match lowered_gs_main.as_mut() {
        Some((lowered_info, lowered_arena)) => (lowered_info, &*lowered_arena),
        None => (info, arena),
    };

    let mut hints = SpirvHints {
        call_counts: vec![0; info.functions.len()],
        ..SpirvHints::default()
    };
    let mut uses_native_f16_hmma = false;
    let mut uses_global_bda = false;
    let mut uses_global_bda_write = false;
    let supports_demote = parameters.definitions.stage == ShaderStage::Fragment
        && parameters
            .host_capabilities
            .supports_demote_to_helper_invocation;
    for (func_index, func) in info.functions.iter().enumerate() {
        if func.name.starts_with("BdaGlobal") {
            uses_global_bda = true;
            if func.name.starts_with("BdaGlobalStore") || func.name.starts_with("BdaGlobalAtomic") {
                uses_global_bda_write = true;
                hints.writes_buffers = true;
            }
        }
        if parameters.host_capabilities.supports_shader_float16
            && matches!(
                func.name.as_str(),
                "Hmma1688F16" | "Hmma16816F16" | "Hmma1688F32" | "Hmma16816F32"
            )
        {
            uses_native_f16_hmma = true;
            // `generate_native_hmma_spirv` picks broadcasts or shuffles per loop mode.
            hints.require_subgroup_cap(spirv::Capability::GroupNonUniformBallot);
            hints.require_subgroup_cap(spirv::Capability::GroupNonUniformShuffle);
            hints.require_subgroup_cap(spirv::Capability::GroupNonUniformQuad);
        }
        scan_ast_for_spirv_hints(arena, func.main_block, &mut hints);
        if func_index == 0 && supports_demote {
            hints.uses_demote |= hints.uses_discard;
        }
    }
    for io_def in &info.io_definitions {
        match io_def.io_variable {
            IoVariable::SubgroupLaneId => {
                hints.require_subgroup_cap(spirv::Capability::GroupNonUniform);
            }
            IoVariable::SubgroupEqMask
            | IoVariable::SubgroupGeMask
            | IoVariable::SubgroupGtMask
            | IoVariable::SubgroupLeMask
            | IoVariable::SubgroupLtMask => {
                hints.require_subgroup_cap(spirv::Capability::GroupNonUniformBallot);
            }
            _ => {}
        }
    }
    // `io_definitions` is a hash set; keep the emitted order stable.
    hints.subgroup_caps.sort_unstable_by_key(|&cap| cap as u32);

    let mut shared_mem_bda_layout: std::collections::HashMap<i32, (u64, u32)> =
        std::collections::HashMap::new();
    let mut shared_mem_bda_stride_bytes: u64 = 0;
    let host_max_smem = parameters
        .host_capabilities
        .maximum_compute_shared_memory_size;
    if parameters.definitions.stage == ShaderStage::Compute
        && parameters.host_capabilities.supports_buffer_device_address
        && host_max_smem > 0
        && !parameters.properties.shared_memories().is_empty()
    {
        let native_internal_smem_bytes = parameters.properties.native_shared_memory_bytes();
        let mut smem_ids: Vec<(i32, i32)> = parameters
            .properties
            .shared_memories()
            .iter()
            .filter(|&(&id, _)| !parameters.properties.is_native_shared_memory(id))
            .map(|(&id, m)| (id, m.array_length.max(1)))
            .collect();
        smem_ids.sort_unstable_by_key(|&(id, _)| id);
        let mut off = 0u64;
        for (id, words) in smem_ids {
            let bytes = u64::from(words as u32) * 4;
            shared_mem_bda_layout.insert(id, (off, words as u32));
            off = (off + bytes + 15) & !15;
        }
        let guest_budget = (host_max_smem as u64).saturating_sub(native_internal_smem_bytes);
        if off > 0 && off > guest_budget {
            shared_mem_bda_stride_bytes = off;
            info.io_definitions
                .insert(IoDefinition::simple(StorageKind::Input, IoVariable::CtaId));
            info.io_definitions.insert(IoDefinition::simple(
                StorageKind::Input,
                IoVariable::NumWorkgroups,
            ));
        } else {
            shared_mem_bda_layout.clear();
        }
    }

    let mut context = CodeGenContext::new(info, arena, parameters);
    context.shared_mem_bda_layout = shared_mem_bda_layout;
    context.shared_mem_bda_stride_bytes = shared_mem_bda_stride_bytes;
    context.uses_global_bda = uses_global_bda;
    context.uses_global_bda_write = uses_global_bda_write;
    context.writes_buffers = hints.writes_buffers;
    context.written_storage_buffers = hints.written_storage_buffers;
    context.all_storage_buffers_written = hints.all_storage_buffers_written;
    context.written_images = hints.written_images;
    context.read_images = hints.read_images;
    context.uses_interlock = hints.uses_interlock;
    context.uses_demote = hints.uses_demote;
    context.tracks_uniform_locals = context
        .host_capabilities
        .supports_shader_non_uniform_indexing
        && context
            .properties
            .textures()
            .values()
            .chain(context.properties.images().values())
            .any(|t| t.array_length != 1);

    // -- Capabilities -----------------------------------------------------

    context.module.add_capability(spirv::Capability::Shader);
    if uses_global_bda || shared_mem_bda_stride_bytes > 0 {
        context
            .module
            .add_extension("SPV_KHR_physical_storage_buffer");
        context
            .module
            .add_capability(spirv::Capability::PhysicalStorageBufferAddresses);
        context.module.add_capability(spirv::Capability::Int64);
        context.module.set_memory_model(
            spirv::AddressingModel::PhysicalStorageBuffer64,
            spirv::MemoryModel::GLSL450,
        );
    } else {
        context
            .module
            .set_memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    }

    for &cap in &hints.subgroup_caps {
        context.module.add_capability(cap);
    }

    // Emit dynamic texture/image capabilities matching actual shader declarations.
    let mut needs_runtime_array = false;
    let mut needs_sampled_1d = false;
    let mut needs_sampled_buffer = false;
    let mut needs_sampled_cube_array = false;
    let mut needs_uniform_tb_non_uniform = false;
    for tex in context.properties.textures().values() {
        let base = tex.sampler_type.base_type();
        if base == crate::enums::SamplerType::TEXTURE_1D.bits() {
            needs_sampled_1d = true;
        }
        if base == crate::enums::SamplerType::TEXTURE_BUFFER.bits() {
            needs_sampled_buffer = true;
        }
        if base == crate::enums::SamplerType::TEXTURE_CUBE.bits() && tex.sampler_type.is_array() {
            needs_sampled_cube_array = true;
        }
        if tex.array_length == 0
            || (context.target_api == TargetApi::Vulkan && tex.set >= 4 && tex.array_length > 8192)
        {
            needs_runtime_array = true;
        }
        if base == crate::enums::SamplerType::TEXTURE_BUFFER.bits() && tex.array_length != 1 {
            needs_uniform_tb_non_uniform = true;
        }
    }
    let mut needs_image_1d = false;
    let mut needs_image_buffer = false;
    let mut needs_image_cube_array = false;
    let mut needs_storage_ms = false;
    let mut needs_storage_read_unformatted = false;
    let mut needs_storage_write_unformatted = false;
    let mut needs_storage_extended = false;
    let mut needs_storage_tb_non_uniform = false;
    for img in context.properties.images().values() {
        let base = img.sampler_type.base_type();
        if base == crate::enums::SamplerType::TEXTURE_1D.bits() {
            needs_image_1d = true;
        }
        if base == crate::enums::SamplerType::TEXTURE_BUFFER.bits() {
            needs_image_buffer = true;
        }
        if base == crate::enums::SamplerType::TEXTURE_CUBE.bits() && img.sampler_type.is_array() {
            needs_image_cube_array = true;
        }
        if img.sampler_type.is_multisample() {
            needs_storage_ms = true;
        }
        if img.format.is_unknown() {
            let pair = img.set_binding_pair();
            let is_written = img.flags.contains(TextureUsageFlags::IMAGE_STORE)
                || context.written_images.contains(&pair);
            let is_read = context.read_images.contains(&pair);
            if is_read {
                needs_storage_read_unformatted = true;
            }
            if is_written {
                needs_storage_write_unformatted = true;
            }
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
        if img.array_length == 0
            || (context.target_api == TargetApi::Vulkan && img.set >= 4 && img.array_length > 8192)
        {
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
    if needs_sampled_buffer {
        context
            .module
            .add_capability(spirv::Capability::SampledBuffer);
    }
    if needs_image_buffer {
        context
            .module
            .add_capability(spirv::Capability::ImageBuffer);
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
    if needs_storage_read_unformatted {
        context
            .module
            .add_capability(spirv::Capability::StorageImageReadWithoutFormat);
    }
    if needs_storage_write_unformatted {
        context
            .module
            .add_capability(spirv::Capability::StorageImageWriteWithoutFormat);
    }
    if needs_storage_extended {
        context
            .module
            .add_capability(spirv::Capability::StorageImageExtendedFormats);
    }
    let needs_tb_non_uniform = context
        .host_capabilities
        .supports_shader_non_uniform_indexing
        && (needs_uniform_tb_non_uniform || needs_storage_tb_non_uniform);
    if needs_runtime_array || needs_tb_non_uniform {
        context.require_extension("SPV_EXT_descriptor_indexing");
    }
    if needs_runtime_array {
        context.require_capability(spirv::Capability::RuntimeDescriptorArray);
    }
    if needs_tb_non_uniform {
        context.require_capability(spirv::Capability::ShaderNonUniform);
        if needs_uniform_tb_non_uniform {
            context
                .require_capability(spirv::Capability::UniformTexelBufferArrayNonUniformIndexing);
        }
        if needs_storage_tb_non_uniform {
            context
                .require_capability(spirv::Capability::StorageTexelBufferArrayNonUniformIndexing);
        }
    }

    if uses_native_f16_hmma
        || (hints.uses_half2 && context.host_capabilities.supports_shader_float16)
    {
        context.module.add_capability(spirv::Capability::Float16);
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
                IoVariable::ViewportIndex,
            )) {
                context
                    .module
                    .add_capability(spirv::Capability::MultiViewport);
            }
            if context.info.io_definitions.contains(&IoDefinition::simple(
                StorageKind::Input,
                IoVariable::ClipDistance,
            )) {
                context
                    .module
                    .add_capability(spirv::Capability::ClipDistance);
            }
            if context.info.io_definitions.contains(&IoDefinition::simple(
                StorageKind::Input,
                IoVariable::SampleId,
            )) {
                context
                    .module
                    .add_capability(spirv::Capability::SampleRateShading);
            }
            if context.uses_interlock
                && context.host_capabilities.supports_fragment_shader_interlock
            {
                context
                    .module
                    .add_capability(spirv::Capability::FragmentShaderPixelInterlockEXT);
                context
                    .module
                    .add_extension("SPV_EXT_fragment_shader_interlock");
            }
            if context.uses_demote {
                context
                    .module
                    .add_capability(spirv::Capability::DemoteToHelperInvocation);
                context
                    .module
                    .add_extension("SPV_EXT_demote_to_helper_invocation");
            }
        }
        ShaderStage::Geometry => {
            context.module.add_capability(spirv::Capability::Geometry);
            context
                .module
                .add_capability(spirv::Capability::ClipDistance);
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
                .add_capability(spirv::Capability::TessellationPointSize);
        }
        ShaderStage::Vertex => {
            context
                .module
                .add_capability(spirv::Capability::ClipDistance);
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

    let total_bda_calls: u32 = context
        .info
        .functions
        .iter()
        .enumerate()
        .filter(|(_, f)| f.name.starts_with("BdaGlobal"))
        .map(|(i, _)| hints.call_counts[i])
        .sum();
    let total_hmma_calls: u32 = context
        .info
        .functions
        .iter()
        .enumerate()
        .filter(|(_, f)| {
            f.name.starts_with("Hmma") || f.name.starts_with("Imma") || f.name == "Movm"
        })
        .map(|(i, _)| hints.call_counts[i])
        .sum();

    for (func_index, &call_count) in hints.call_counts.iter().enumerate().take(num_functions) {
        // `BdaGlobal*` bodies are placeholders: `bda::gen_call` lowers every call
        // to shared page-walk and access helpers instead.
        if BdaGlobalKind::from_name(&context.info.functions[func_index].name).is_some() {
            continue;
        }
        generate_function(
            &mut context,
            func_index,
            call_count,
            total_bda_calls,
            total_hmma_calls,
        );
    }

    let bda_controls = bda_helper_controls(&context, total_hmma_calls);
    bda::emit_helpers(&mut context, bda_controls);

    // -- Output -----------------------------------------------------------

    context.module.generate()
}

/// Chooses which global memory helpers stay out of line, from the calls emitted by all
/// functions.
fn bda_helper_controls(context: &CodeGenContext<'_>, total_hmma_calls: u32) -> BdaHelperControls {
    let out_of_line_if = |condition: bool| {
        if condition {
            spirv::FunctionControl::DONT_INLINE
        } else {
            spirv::FunctionControl::NONE
        }
    };
    // Inlining page walks alongside unrolled HMMA blocks explodes IGC compile
    // times and EU register pressure; everything else is left to the driver.
    let has_hmma = total_hmma_calls > 0;
    let max_direct_calls = if has_hmma {
        MAX_INLINE_BDA_DIRECT_CALLS_HMMA
    } else {
        MAX_INLINE_BDA_DIRECT_CALLS
    };
    BdaHelperControls {
        walk: out_of_line_if(has_hmma || context.bda_walk_calls > MAX_INLINE_BDA_WALKS),
        access: out_of_line_if(has_hmma || context.bda_access_calls > MAX_INLINE_BDA_ACCESS_CALLS),
        direct_access: out_of_line_if(context.bda_direct_access_calls > max_direct_calls),
        subword_store: out_of_line_if(
            has_hmma || context.bda_subword_store_calls > MAX_INLINE_BDA_SUBWORD_STORES,
        ),
    }
}

fn scan_ast_for_spirv_hints(arena: &AstArena, node: NodeId, hints: &mut SpirvHints) {
    if node == NodeId::INVALID {
        return;
    }
    match arena.get(node) {
        AstNodeData::Block { condition, .. } => {
            if let Some(c) = *condition {
                scan_ast_for_spirv_hints(arena, c, hints);
            }
            for child in arena.iter_block_children(node) {
                scan_ast_for_spirv_hints(arena, child, hints);
            }
        }
        AstNodeData::Assignment { source, .. } => {
            scan_ast_for_spirv_hints(arena, *source, hints);
        }
        AstNodeData::Operation {
            inst,
            storage_kind,
            sources,
            sources_count,
            ..
        } => {
            let opc = inst.opcode();
            if let Some(cap) = subgroup_capability(arena, opc, sources) {
                hints.require_subgroup_cap(cap);
            } else if opc == Instruction::CALL.opcode() {
                if let Some(&first) = sources.first() {
                    if let AstNodeData::Operand(o) = arena.get(first) {
                        if o.op_type == OperandType::Constant && o.value >= 0 {
                            if let Some(slot) = hints.call_counts.get_mut(o.value as usize) {
                                *slot = slot.saturating_add(1);
                            }
                        }
                    }
                }
            } else if opc == Instruction::FSI_BEGIN.opcode() || opc == Instruction::FSI_END.opcode()
            {
                hints.uses_interlock = true;
            } else if opc == Instruction::DISCARD.opcode() {
                hints.uses_discard = true;
            } else if opc == Instruction::DEMOTE.opcode() {
                hints.uses_demote = true;
            } else if opc == Instruction::HALF2_ADD.opcode()
                || opc == Instruction::HALF2_MUL.opcode()
                || opc == Instruction::HALF2_FMA.opcode()
            {
                hints.uses_half2 = true;
            } else if *storage_kind == StorageKind::StorageBuffer
                && (opc == Instruction::STORE.opcode() || inst.is_atomic())
            {
                hints.writes_buffers = true;
                if let Some(&first) = sources.first() {
                    if let AstNodeData::Operand(o) = arena.get(first) {
                        if o.op_type == OperandType::Constant {
                            hints.written_storage_buffers.insert(o.value);
                        } else {
                            hints.all_storage_buffers_written = true;
                        }
                    } else {
                        hints.all_storage_buffers_written = true;
                    }
                } else {
                    hints.all_storage_buffers_written = true;
                }
            }
            for &src in &sources[..(*sources_count).min(sources.len())] {
                scan_ast_for_spirv_hints(arena, src, hints);
            }
        }
        AstNodeData::TextureOperation {
            inst,
            sources,
            sources_count,
            tex_data,
            ..
        } => {
            let pair = SetBindingPair::new(tex_data.set, tex_data.binding);
            if inst.is_image_store() {
                hints.writes_buffers = true;
                hints.written_images.insert(pair);
            }
            if inst.opcode() == Instruction::IMAGE_LOAD.opcode()
                || inst.opcode() == Instruction::IMAGE_ATOMIC.opcode()
            {
                hints.read_images.insert(pair);
            }
            for &src in &sources[..(*sources_count).min(sources.len())] {
                scan_ast_for_spirv_hints(arena, src, hints);
            }
        }
        _ => {}
    }
}

/// Returns the capability required by the instruction `instructions.rs` emits
/// for subgroup opcode `opc`, or `None` when it is not a subgroup operation.
fn subgroup_capability(
    arena: &AstArena,
    opc: u32,
    sources: &[NodeId],
) -> Option<spirv::Capability> {
    let cap = if opc == Instruction::BALLOT.opcode() {
        spirv::Capability::GroupNonUniformBallot
    } else if opc == Instruction::SHUFFLE.opcode() {
        // A constant lane is emitted as `OpGroupNonUniformBroadcast`.
        let is_const_lane = sources.get(1).is_some_and(|&lane| {
            matches!(
                arena.get(lane),
                AstNodeData::Operand(o) if o.op_type == OperandType::Constant
            )
        });
        if is_const_lane {
            spirv::Capability::GroupNonUniformBallot
        } else {
            spirv::Capability::GroupNonUniformShuffle
        }
    } else if opc == Instruction::SHUFFLE_XOR.opcode() {
        spirv::Capability::GroupNonUniformShuffle
    } else if opc == Instruction::SHUFFLE_DOWN.opcode() || opc == Instruction::SHUFFLE_UP.opcode() {
        spirv::Capability::GroupNonUniformShuffleRelative
    } else if opc == Instruction::SHUFFLE_QUAD_BROADCAST.opcode()
        || opc == Instruction::SHUFFLE_QUAD_SWAP.opcode()
    {
        spirv::Capability::GroupNonUniformQuad
    } else if opc == Instruction::VOTE_ALL.opcode()
        || opc == Instruction::VOTE_ALL_EQUAL.opcode()
        || opc == Instruction::VOTE_ANY.opcode()
    {
        spirv::Capability::GroupNonUniformVote
    } else if opc == Instruction::SUBGROUP_REDUCE.opcode() {
        spirv::Capability::GroupNonUniformArithmetic
    } else if opc == Instruction::SUBGROUP_BARRIER.opcode() {
        spirv::Capability::GroupNonUniform
    } else {
        return None;
    };
    Some(cap)
}

fn generate_function(
    context: &mut CodeGenContext<'_>,
    func_index: usize,
    call_count: u32,
    total_bda_calls: u32,
    total_hmma_calls: u32,
) {
    let (function, spv_func) = context.get_function(func_index).clone();

    context.current_function = Some(function.clone());
    // Re-open the function for body generation.
    // NOTE: In rspirv, we need a different approach - we generate inline.
    // For now, we generate the function body. The function was already declared.
    context.start_function(func_index == 0);
    if func_index == 0 && !context.host_capabilities.supports_shader_barrier_divergence {
        context.uniform_barriers =
            crate::structured_ir::uniformity::analyze_uniform_barriers_with_functions(
                context.arena,
                function.main_block,
                &context.info.functions,
            );
    } else {
        context.uniform_barriers.clear();
    }

    // Rebuild function (rspirv requires sequential build).
    // Pass `in_arguments` by value (zero Pointer Function allocas) and
    // `out_arguments` by `Pointer Function` so drivers can compile helpers
    // without forced inlining or scratch-memory spilling.
    let ret_type = context.get_type(function.return_type, 1);
    let in_count = function.in_arguments.len();
    let total_args = in_count + function.out_arguments.len();
    let mut func_arg_types = Vec::with_capacity(total_args);
    for arg_index in 0..total_args {
        let arg_type = function.get_argument_type(arg_index);
        let spv_type = context.get_type(arg_type, 1);
        if arg_index < in_count {
            func_arg_types.push(spv_type);
        } else {
            let ptr_type =
                context
                    .module
                    .type_pointer(None, spirv::StorageClass::Function, spv_type);
            func_arg_types.push(ptr_type);
        }
    }
    let func_ctrl = if function.name.starts_with("Hmma")
        || function.name.starts_with("Imma")
        || function.name == "Movm"
    {
        // Keep DONT_INLINE for shaders with many matrix-helper calls (or when
        // combined with `PhysicalStorageBuffer64` BDA helpers, where inlining
        // unrolled HMMA blocks alongside A64 page-table walks explodes IGC
        // compile times and EU register pressure).
        let inline_limit = if total_bda_calls > 0 {
            4
        } else if function.name == "Movm" {
            8
        } else {
            24
        };
        if call_count > inline_limit {
            spirv::FunctionControl::DONT_INLINE
        } else {
            spirv::FunctionControl::INLINE
        }
    } else {
        spirv::FunctionControl::NONE
    };
    let func_type = context.module.type_function(ret_type, &func_arg_types);
    let _func_id = context
        .module
        .begin_function(ret_type, Some(spv_func), func_ctrl, func_type)
        .expect("begin function");

    let force_hmma_f32_ir = std::env::var_os("RYUJINX_HMMA_F32_IR").is_some();
    let native_hmma_spec =
        if context.host_capabilities.supports_shader_float16 && !force_hmma_f32_ir {
            match function.name.as_str() {
                "Hmma1688F16" => Some((1usize, false)),
                "Hmma16816F16" => Some((2usize, false)),
                "Hmma1688F32" => Some((1usize, true)),
                "Hmma16816F32" => Some((2usize, true)),
                _ => None,
            }
        } else {
            None
        };

    declarations::declare_parameters(context, &function);

    context.enter_block(function.main_block);

    if let Some((chunks, f32_acc)) = native_hmma_spec {
        let force_chunk_loop = std::env::var_os("RYUJINX_HMMA_CHUNK_LOOP").is_some();
        let loop_mode = if func_ctrl != spirv::FunctionControl::DONT_INLINE {
            NativeHmmaLoopMode::Unrolled
        } else if chunks == 2 && (total_hmma_calls <= 48 || force_chunk_loop) {
            NativeHmmaLoopMode::ChunkLoop
        } else {
            NativeHmmaLoopMode::CompactLoop
        };
        generate_native_hmma_spirv(context, &function, chunks, f32_acc, loop_mode);
        context.module.end_function().expect("end function");
        return;
    }

    declarations::declare_locals(context, &function);

    if func_index == 0
        && total_hmma_calls > 48
        && context.host_capabilities.supports_shader_float16
        && !force_hmma_f32_ir
        && std::env::var_os("RYUJINX_NO_HMMA_BATCH").is_none()
    {
        let u32_ty = context.type_u32();
        let len_c = context
            .module
            .constant_bit32(u32_ty, super::context::HMMA_BATCH_MAX as u32);
        let arr_ty = context.module.type_array(u32_ty, len_c);
        let ptr_arr_ty = context
            .module
            .type_pointer(None, spirv::StorageClass::Function, arr_ty);
        let ptr_u32 = context
            .module
            .type_pointer(None, spirv::StorageClass::Function, u32_ty);
        let arg_arrs = std::array::from_fn(|_| {
            context
                .module
                .variable(ptr_arr_ty, None, spirv::StorageClass::Function, None)
        });
        let res_arrs = std::array::from_fn(|_| {
            context
                .module
                .variable(ptr_arr_ty, None, spirv::StorageClass::Function, None)
        });
        context.hmma_batch_scratch = Some(super::context::HmmaBatchScratch {
            arg_arrs,
            res_arrs,
            ptr_u32,
        });
    } else {
        context.hmma_batch_scratch = None;
    }

    // Must run AFTER all `OpVariable Function` declarations in the entry block.
    context.current_shared_mem_bda_base = if context.shared_mem_bda_stride_bytes > 0 {
        Some(emit_shared_mem_bda_base(context))
    } else {
        None
    };

    let main_terminated = generate_block(context, function.main_block);
    context.hmma_batch_scratch = None;
    context.current_shared_mem_bda_base = None;

    // Ensure function ends with a return unless the main block already emitted
    // a terminator (`RETURN` / `DISCARD`).
    if !main_terminated {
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

/// Computes the 64-bit `PhysicalStorageBuffer` base address for the current
/// workgroup's spilled shared-memory slab:
/// `scratch_base + u64((wg_linear & slot_mask)) * stride_bytes`.
fn emit_shared_mem_bda_base(context: &mut CodeGenContext<'_>) -> spv_generator::Word {
    let u32_ty = context.type_u32();
    let s32_ty = context.type_s32();
    let u64_ty = context.module.type_int(64, 0);
    let u32v3_ty = context.module.type_vector(u32_ty, 3);
    let u32v4_ty = context.module.type_vector(u32_ty, 4);

    // Load `(base_lo, base_hi, slot_mask, _)` from `support_buffer[SHARED_MEM_SCRATCH_ADDR]`.
    let sup_var = context.constant_buffers[&(crate::constants::SUPPORT_BUFFER_BINDING as i32)];
    let ptr_u32v4 = context
        .module
        .type_pointer(None, spirv::StorageClass::Uniform, u32v4_ty);
    let field_idx = context.module.constant_bit32(
        s32_ty,
        crate::constants::support_buffer_field::SHARED_MEM_SCRATCH_ADDR as u32,
    );
    let sup_ptr = context
        .module
        .access_chain(ptr_u32v4, sup_var, [field_idx])
        .expect("ac smem scratch");
    let sup_vec = context
        .module
        .load(u32v4_ty, sup_ptr, None)
        .expect("load smem scratch");
    let base_lo = context
        .module
        .composite_extract(u32_ty, sup_vec, [0])
        .expect("smem lo");
    let base_hi = context
        .module
        .composite_extract(u32_ty, sup_vec, [1])
        .expect("smem hi");
    let slot_mask = context
        .module
        .composite_extract(u32_ty, sup_vec, [2])
        .expect("smem mask");

    let c32_u64 = context.module.constant_bit64(u64_ty, 32);
    let lo64 = context
        .module
        .u_convert(u64_ty, base_lo)
        .expect("smem lo64");
    let hi64 = context
        .module
        .u_convert(u64_ty, base_hi)
        .expect("smem hi64");
    let hi_sh = context
        .module
        .shift_left_logical(u64_ty, hi64, c32_u64)
        .expect("smem shl");
    let scratch_base = context
        .module
        .bitwise_or(u64_ty, lo64, hi_sh)
        .expect("smem base");

    // `wg_linear = wg.x + nwg.x * (wg.y + nwg.y * wg.z)`
    let wg_var = context.inputs[&IoDefinition::simple(StorageKind::Input, IoVariable::CtaId)];
    let nwg_var =
        context.inputs[&IoDefinition::simple(StorageKind::Input, IoVariable::NumWorkgroups)];
    let wg_vec = context
        .module
        .load(u32v3_ty, wg_var, None)
        .expect("load wg");
    let nwg_vec = context
        .module
        .load(u32v3_ty, nwg_var, None)
        .expect("load nwg");
    let wg_x = context
        .module
        .composite_extract(u32_ty, wg_vec, [0])
        .expect("wg.x");
    let wg_y = context
        .module
        .composite_extract(u32_ty, wg_vec, [1])
        .expect("wg.y");
    let wg_z = context
        .module
        .composite_extract(u32_ty, wg_vec, [2])
        .expect("wg.z");
    let nwg_x = context
        .module
        .composite_extract(u32_ty, nwg_vec, [0])
        .expect("nwg.x");
    let nwg_y = context
        .module
        .composite_extract(u32_ty, nwg_vec, [1])
        .expect("nwg.y");
    let z_ny = context.module.i_mul(u32_ty, wg_z, nwg_y).expect("z*ny");
    let yz = context.module.i_add(u32_ty, z_ny, wg_y).expect("z*ny+y");
    let yz_nx = context.module.i_mul(u32_ty, yz, nwg_x).expect("yz*nx");
    let wg_linear = context.module.i_add(u32_ty, yz_nx, wg_x).expect("wg_lin");
    let wg_slot = context
        .module
        .bitwise_and(u32_ty, wg_linear, slot_mask)
        .expect("wg_slot");

    let slot64 = context.module.u_convert(u64_ty, wg_slot).expect("slot64");
    let stride64 = context
        .module
        .constant_bit64(u64_ty, context.shared_mem_bda_stride_bytes);
    let wg_off = context
        .module
        .i_mul(u64_ty, slot64, stride64)
        .expect("wg_off");
    context
        .module
        .i_add(u64_ty, scratch_base, wg_off)
        .expect("wg_base")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NativeHmmaLoopMode {
    /// Fully unrolled K=8/K=16 with `QuadBroadcast` (for inlined small-call kernels).
    Unrolled,
    /// 2-iteration `DONT_UNROLL` chunk loop with unrolled `j=0..4` `QuadBroadcast`
    /// (fastest on large-call-count `DONT_INLINE` kernels where IGC keeps `calla`).
    ChunkLoop,
    /// 8-iteration `DONT_UNROLL` compact loop (minimal GRF pressure / fast compile
    /// on mid-call-count `41..=120` kernels).
    CompactLoop,
}

/// Emits an Ampere warp-cooperative `HMMA.168{8,16}.{F16,F32}` helper directly
/// in SPIR-V using native `OpTypeFloat 16` (`f16vec2`) arithmetic, zero-cost
/// `OpBitcast` unpacking/packing, `OpGroupNonUniformQuadBroadcast` for `A`,
/// and compact `OpGroupNonUniformShuffle` for `B`.
fn generate_native_hmma_spirv(
    context: &mut CodeGenContext<'_>,
    function: &crate::structured_ir::structured_function::StructuredFunction,
    chunks: usize,
    f32_acc: bool,
    loop_mode: NativeHmmaLoopMode,
) {
    let a_regs = chunks * 2;
    let b_regs = chunks;
    let c_base = a_regs + b_regs;

    let u32_ty = context.type_u32();
    let bool_ty = context.module.type_bool();
    let f16_ty = context.module.type_float(16);
    let f16v2_ty = context.module.type_vector(f16_ty, 2);
    let f32_ty = context.type_fp32();
    let f32v2_ty = context.module.type_vector(f32_ty, 2);
    let exec_subgroup = context
        .module
        .constant_bit32(u32_ty, spirv::Scope::Subgroup as u32);
    let c_not31 = context.module.constant_bit32(u32_ty, !31u32);
    let c_3 = context.module.constant_bit32(u32_ty, 3);
    let c_4 = context.module.constant_bit32(u32_ty, 4);
    let c_j: [spv_generator::Word; 4] =
        std::array::from_fn(|j| context.module.constant_bit32(u32_ty, j as u32));

    let lane_io = IoDefinition::simple(StorageKind::Input, IoVariable::SubgroupLaneId);
    let raw_lane = context
        .module
        .load(u32_ty, context.inputs[&lane_io], None)
        .expect("load subgroup lane");
    let warp_base = context
        .module
        .bitwise_and(u32_ty, raw_lane, c_not31)
        .expect("and");
    let t = context
        .module
        .bitwise_and(u32_ty, raw_lane, c_3)
        .expect("and");
    let t8_raw = context
        .module
        .shift_left_logical(u32_ty, t, c_3)
        .expect("shl");
    let t8 = context
        .module
        .bitwise_or(u32_ty, warp_base, t8_raw)
        .expect("or");
    let t8_p4 = context.module.bitwise_or(u32_ty, t8, c_4).expect("or");

    // Constant-lane broadcasts read lanes `0..31`; only emit them when the host
    // subgroup is exactly 32 lanes wide so SIMD16 hosts never broadcast from
    // out-of-range lanes `16..31`.
    let use_const_bcast = context.host_capabilities.subgroup_size == 32;
    let (t_bit0, t_bit1) = if use_const_bcast {
        let b0_v = context
            .module
            .bitwise_and(u32_ty, t, c_j[1])
            .expect("and t bit0");
        let b1_v = context
            .module
            .bitwise_and(u32_ty, t, c_j[2])
            .expect("and t bit1");
        (
            context
                .module
                .i_not_equal(bool_ty, b0_v, c_j[0])
                .expect("t_bit0"),
            context
                .module
                .i_not_equal(bool_ty, b1_v, c_j[0])
                .expect("t_bit1"),
        )
    } else {
        (c_j[0], c_j[0])
    };
    let c_bcast_lanes: [spv_generator::Word; 32] =
        std::array::from_fn(|l| context.module.constant_bit32(u32_ty, l as u32));

    let arg_u32 = |ctx: &mut CodeGenContext<'_>, idx: usize| -> spv_generator::Word {
        let arg_ty = function.in_arguments[idx];
        ctx.get_argument(AggregateType::U32, idx, arg_ty)
    };
    let read_f32_arg = |ctx: &mut CodeGenContext<'_>, idx: usize| -> spv_generator::Word {
        let arg_ty = function.in_arguments[idx];
        ctx.get_argument(AggregateType::FP32, idx, arg_ty)
    };

    // Accumulate HMMA dot products in FP32 even when C/D are packed FP16,
    // matching Ampere Tensor Core internal accumulation precision and avoiding
    // 16 sequential FP16 roundings/subnormal flushes in deep DLSS/DLAA UNets.
    let internal_f32 = true;

    let init_r0 = if f32_acc {
        let c0 = read_f32_arg(context, c_base);
        let c1 = read_f32_arg(context, c_base + 1);
        context
            .module
            .composite_construct(f32v2_ty, [c0, c1])
            .expect("vec2 c01")
    } else {
        let c0 = arg_u32(context, c_base);
        let h = context.module.bitcast(f16v2_ty, c0).expect("bitcast c0");
        if internal_f32 {
            context.module.f_convert(f32v2_ty, h).expect("fcvt c0")
        } else {
            h
        }
    };
    let init_r1 = if f32_acc {
        let c2 = read_f32_arg(context, c_base + 2);
        let c3 = read_f32_arg(context, c_base + 3);
        context
            .module
            .composite_construct(f32v2_ty, [c2, c3])
            .expect("vec2 c23")
    } else {
        let c1 = arg_u32(context, c_base + 1);
        let h = context.module.bitcast(f16v2_ty, c1).expect("bitcast c1");
        if internal_f32 {
            context.module.f_convert(f32v2_ty, h).expect("fcvt c1")
        } else {
            h
        }
    };

    let acc_ty = if internal_f32 { f32v2_ty } else { f16v2_ty };

    let emit_chunk = |ctx: &mut CodeGenContext<'_>,
                      a0_p: spv_generator::Word,
                      a1_p: spv_generator::Word,
                      b_p: spv_generator::Word,
                      mut r0: spv_generator::Word,
                      mut r1: spv_generator::Word|
     -> (spv_generator::Word, spv_generator::Word) {
        for (j, &c_lane) in c_j.iter().enumerate() {
            let va0 = ctx
                .module
                .group_non_uniform_quad_broadcast(u32_ty, exec_subgroup, a0_p, c_lane)
                .expect("quad_broadcast a0");
            let va1 = ctx
                .module
                .group_non_uniform_quad_broadcast(u32_ty, exec_subgroup, a1_p, c_lane)
                .expect("quad_broadcast a1");

            let (vb0, vb1) = if use_const_bcast {
                let pick_b = |ctx: &mut CodeGenContext<'_>, base: usize| -> spv_generator::Word {
                    let s0 = ctx
                        .module
                        .group_non_uniform_broadcast(
                            u32_ty,
                            exec_subgroup,
                            b_p,
                            c_bcast_lanes[base],
                        )
                        .expect("bcast b0");
                    let s1 = ctx
                        .module
                        .group_non_uniform_broadcast(
                            u32_ty,
                            exec_subgroup,
                            b_p,
                            c_bcast_lanes[base + 8],
                        )
                        .expect("bcast b1");
                    let s2 = ctx
                        .module
                        .group_non_uniform_broadcast(
                            u32_ty,
                            exec_subgroup,
                            b_p,
                            c_bcast_lanes[base + 16],
                        )
                        .expect("bcast b2");
                    let s3 = ctx
                        .module
                        .group_non_uniform_broadcast(
                            u32_ty,
                            exec_subgroup,
                            b_p,
                            c_bcast_lanes[base + 24],
                        )
                        .expect("bcast b3");
                    let s01 = ctx.module.select(u32_ty, t_bit0, s1, s0).expect("sel b01");
                    let s23 = ctx.module.select(u32_ty, t_bit0, s3, s2).expect("sel b23");
                    ctx.module
                        .select(u32_ty, t_bit1, s23, s01)
                        .expect("sel b0123")
                };
                (pick_b(ctx, j), pick_b(ctx, 4 + j))
            } else {
                let src_b0 = if j == 0 {
                    t8
                } else {
                    ctx.module.bitwise_or(u32_ty, t8, c_j[j]).expect("or b0")
                };
                let src_b1 = if j == 0 {
                    t8_p4
                } else {
                    ctx.module.bitwise_or(u32_ty, t8_p4, c_j[j]).expect("or b1")
                };
                let vb0 = ctx
                    .module
                    .group_non_uniform_shuffle(u32_ty, exec_subgroup, b_p, src_b0)
                    .expect("shuffle b0");
                let vb1 = ctx
                    .module
                    .group_non_uniform_shuffle(u32_ty, exec_subgroup, b_p, src_b1)
                    .expect("shuffle b1");
                (vb0, vb1)
            };

            let a0_h = ctx.module.bitcast(f16v2_ty, va0).expect("bitcast a0");
            let a1_h = ctx.module.bitcast(f16v2_ty, va1).expect("bitcast a1");
            let b0_h = ctx.module.bitcast(f16v2_ty, vb0).expect("bitcast b0");
            let b1_h = ctx.module.bitcast(f16v2_ty, vb1).expect("bitcast b1");

            let (a0_v, a1_v, b0_v, b1_v) = if internal_f32 {
                (
                    ctx.module.f_convert(f32v2_ty, a0_h).expect("fcvt a0"),
                    ctx.module.f_convert(f32v2_ty, a1_h).expect("fcvt a1"),
                    ctx.module.f_convert(f32v2_ty, b0_h).expect("fcvt b0"),
                    ctx.module.f_convert(f32v2_ty, b1_h).expect("fcvt b1"),
                )
            } else {
                (a0_h, a1_h, b0_h, b1_h)
            };

            let b_lo = ctx
                .module
                .vector_shuffle(acc_ty, b0_v, b1_v, [0, 2])
                .expect("shuf b_lo");
            let b_hi = ctx
                .module
                .vector_shuffle(acc_ty, b0_v, b1_v, [1, 3])
                .expect("shuf b_hi");

            let a0_lo = ctx
                .module
                .vector_shuffle(acc_ty, a0_v, a0_v, [0, 0])
                .expect("shuf a0_lo");
            let a0_hi = ctx
                .module
                .vector_shuffle(acc_ty, a0_v, a0_v, [1, 1])
                .expect("shuf a0_hi");
            let a1_lo = ctx
                .module
                .vector_shuffle(acc_ty, a1_v, a1_v, [0, 0])
                .expect("shuf a1_lo");
            let a1_hi = ctx
                .module
                .vector_shuffle(acc_ty, a1_v, a1_v, [1, 1])
                .expect("shuf a1_hi");

            r0 = ctx
                .module
                .glsl_fma(acc_ty, a0_lo, b_lo, r0)
                .expect("fma r0 lo");
            r0 = ctx
                .module
                .glsl_fma(acc_ty, a0_hi, b_hi, r0)
                .expect("fma r0 hi");
            r1 = ctx
                .module
                .glsl_fma(acc_ty, a1_lo, b_lo, r1)
                .expect("fma r1 lo");
            r1 = ctx
                .module
                .glsl_fma(acc_ty, a1_hi, b_hi, r1)
                .expect("fma r1 hi");
        }
        (r0, r1)
    };

    let (acc_r0, acc_r1) = match loop_mode {
        NativeHmmaLoopMode::CompactLoop => {
            let total_iters = (chunks * 4) as u32;
            let c_total = context.module.constant_bit32(u32_ty, total_iters);
            let c_not3 = context.module.constant_bit32(u32_ty, !3u32);
            let a_base = context
                .module
                .bitwise_and(u32_ty, raw_lane, c_not3)
                .expect("and a_base");

            let a0_0 = arg_u32(context, 0);
            let a1_0 = arg_u32(context, 1);
            let b_0 = arg_u32(context, a_regs);
            let (a0_1, a1_1, b_1) = if chunks == 2 {
                (
                    arg_u32(context, 2),
                    arg_u32(context, 3),
                    arg_u32(context, a_regs + 1),
                )
            } else {
                (a0_0, a1_0, b_0)
            };

            let preheader_lbl = context.get_first_label(function.main_block);
            let header_lbl = context.module.id();
            let body_lbl = context.module.id();
            let continue_lbl = context.module.id();
            let merge_lbl = context.module.id();
            let next_iter_id = context.module.id();
            let next_r0_id = context.module.id();
            let next_r1_id = context.module.id();

            context.module.branch(header_lbl).expect("br header");

            // Loop header
            context
                .module
                .begin_block(Some(header_lbl))
                .expect("header block");
            let iter = context
                .module
                .phi(
                    u32_ty,
                    [(c_j[0], preheader_lbl), (next_iter_id, continue_lbl)],
                )
                .expect("phi iter");
            let phi_r0 = context
                .module
                .phi(
                    acc_ty,
                    [(init_r0, preheader_lbl), (next_r0_id, continue_lbl)],
                )
                .expect("phi r0");
            let phi_r1 = context
                .module
                .phi(
                    acc_ty,
                    [(init_r1, preheader_lbl), (next_r1_id, continue_lbl)],
                )
                .expect("phi r1");
            context
                .module
                .loop_merge(merge_lbl, continue_lbl, spirv::LoopControl::DONT_UNROLL)
                .expect("loop_merge");
            context.module.branch(body_lbl).expect("br body");

            // Loop body (single K=2 step per iteration: minimal GRF footprint, zero spills)
            context
                .module
                .begin_block(Some(body_lbl))
                .expect("body block");
            let (a0_p, a1_p, b_p) = if chunks == 2 {
                let chunk_bit = context
                    .module
                    .bitwise_and(u32_ty, iter, c_4)
                    .expect("and chunk");
                let is1 = context
                    .module
                    .i_not_equal(bool_ty, chunk_bit, c_j[0])
                    .expect("ineq");
                (
                    context
                        .module
                        .select(u32_ty, is1, a0_1, a0_0)
                        .expect("sel a0"),
                    context
                        .module
                        .select(u32_ty, is1, a1_1, a1_0)
                        .expect("sel a1"),
                    context.module.select(u32_ty, is1, b_1, b_0).expect("sel b"),
                )
            } else {
                (a0_0, a1_0, b_0)
            };
            let j_val = context
                .module
                .bitwise_and(u32_ty, iter, c_3)
                .expect("and j");
            let src_a = context
                .module
                .bitwise_or(u32_ty, a_base, j_val)
                .expect("or src_a");
            let src_b0 = context
                .module
                .bitwise_or(u32_ty, t8, j_val)
                .expect("or src_b0");
            let src_b1 = context
                .module
                .bitwise_or(u32_ty, t8_p4, j_val)
                .expect("or src_b1");

            let va0 = context
                .module
                .group_non_uniform_shuffle(u32_ty, exec_subgroup, a0_p, src_a)
                .expect("shuffle a0");
            let va1 = context
                .module
                .group_non_uniform_shuffle(u32_ty, exec_subgroup, a1_p, src_a)
                .expect("shuffle a1");
            let vb0 = context
                .module
                .group_non_uniform_shuffle(u32_ty, exec_subgroup, b_p, src_b0)
                .expect("shuffle b0");
            let vb1 = context
                .module
                .group_non_uniform_shuffle(u32_ty, exec_subgroup, b_p, src_b1)
                .expect("shuffle b1");

            let a0_h = context.module.bitcast(f16v2_ty, va0).expect("bitcast a0");
            let a1_h = context.module.bitcast(f16v2_ty, va1).expect("bitcast a1");
            let b0_h = context.module.bitcast(f16v2_ty, vb0).expect("bitcast b0");
            let b1_h = context.module.bitcast(f16v2_ty, vb1).expect("bitcast b1");

            let (a0_v, a1_v, b0_v, b1_v) = if internal_f32 {
                (
                    context.module.f_convert(f32v2_ty, a0_h).expect("fcvt a0"),
                    context.module.f_convert(f32v2_ty, a1_h).expect("fcvt a1"),
                    context.module.f_convert(f32v2_ty, b0_h).expect("fcvt b0"),
                    context.module.f_convert(f32v2_ty, b1_h).expect("fcvt b1"),
                )
            } else {
                (a0_h, a1_h, b0_h, b1_h)
            };

            let b_lo = context
                .module
                .vector_shuffle(acc_ty, b0_v, b1_v, [0, 2])
                .expect("shuf b_lo");
            let b_hi = context
                .module
                .vector_shuffle(acc_ty, b0_v, b1_v, [1, 3])
                .expect("shuf b_hi");
            let a0_lo = context
                .module
                .vector_shuffle(acc_ty, a0_v, a0_v, [0, 0])
                .expect("shuf a0_lo");
            let a0_hi = context
                .module
                .vector_shuffle(acc_ty, a0_v, a0_v, [1, 1])
                .expect("shuf a0_hi");
            let a1_lo = context
                .module
                .vector_shuffle(acc_ty, a1_v, a1_v, [0, 0])
                .expect("shuf a1_lo");
            let a1_hi = context
                .module
                .vector_shuffle(acc_ty, a1_v, a1_v, [1, 1])
                .expect("shuf a1_hi");

            let out_r0 = context
                .module
                .glsl_fma(acc_ty, a0_lo, b_lo, phi_r0)
                .expect("fma r0 lo");
            let out_r0 = context
                .module
                .glsl_fma(acc_ty, a0_hi, b_hi, out_r0)
                .expect("fma r0 hi");
            let out_r1 = context
                .module
                .glsl_fma(acc_ty, a1_lo, b_lo, phi_r1)
                .expect("fma r1 lo");
            let out_r1 = context
                .module
                .glsl_fma(acc_ty, a1_hi, b_hi, out_r1)
                .expect("fma r1 hi");
            context.module.branch(continue_lbl).expect("br continue");

            // Continue block
            context
                .module
                .begin_block(Some(continue_lbl))
                .expect("continue block");
            context
                .module
                .copy_object_with_id(acc_ty, next_r0_id, out_r0)
                .expect("copy r0");
            context
                .module
                .copy_object_with_id(acc_ty, next_r1_id, out_r1)
                .expect("copy r1");
            let iter_inc = context.module.i_add(u32_ty, iter, c_j[1]).expect("iadd");
            context
                .module
                .copy_object_with_id(u32_ty, next_iter_id, iter_inc)
                .expect("copy iter");
            let keep_going = context
                .module
                .u_less_than(bool_ty, next_iter_id, c_total)
                .expect("ult");
            context
                .module
                .branch_conditional(keep_going, header_lbl, merge_lbl, [])
                .expect("br cond");

            // Merge block
            context
                .module
                .begin_block(Some(merge_lbl))
                .expect("merge block");
            (next_r0_id, next_r1_id)
        }
        NativeHmmaLoopMode::ChunkLoop => {
            let a0_0 = arg_u32(context, 0);
            let a1_0 = arg_u32(context, 1);
            let a0_1 = arg_u32(context, 2);
            let a1_1 = arg_u32(context, 3);
            let b_0 = arg_u32(context, a_regs);
            let b_1 = arg_u32(context, a_regs + 1);

            let preheader_lbl = context.get_first_label(function.main_block);
            let header_lbl = context.module.id();
            let body_lbl = context.module.id();
            let continue_lbl = context.module.id();
            let merge_lbl = context.module.id();
            let next_iter_id = context.module.id();
            let next_r0_id = context.module.id();
            let next_r1_id = context.module.id();

            context.module.branch(header_lbl).expect("br header");
            context
                .module
                .begin_block(Some(header_lbl))
                .expect("header block");
            let iter = context
                .module
                .phi(
                    u32_ty,
                    [(c_j[0], preheader_lbl), (next_iter_id, continue_lbl)],
                )
                .expect("phi iter");
            let phi_r0 = context
                .module
                .phi(
                    acc_ty,
                    [(init_r0, preheader_lbl), (next_r0_id, continue_lbl)],
                )
                .expect("phi r0");
            let phi_r1 = context
                .module
                .phi(
                    acc_ty,
                    [(init_r1, preheader_lbl), (next_r1_id, continue_lbl)],
                )
                .expect("phi r1");
            context
                .module
                .loop_merge(merge_lbl, continue_lbl, spirv::LoopControl::DONT_UNROLL)
                .expect("loop_merge");
            context.module.branch(body_lbl).expect("br body");

            context
                .module
                .begin_block(Some(body_lbl))
                .expect("body block");
            let is1 = context
                .module
                .i_not_equal(bool_ty, iter, c_j[0])
                .expect("ineq");
            let a0_p = context
                .module
                .select(u32_ty, is1, a0_1, a0_0)
                .expect("sel a0");
            let a1_p = context
                .module
                .select(u32_ty, is1, a1_1, a1_0)
                .expect("sel a1");
            let b_p = context.module.select(u32_ty, is1, b_1, b_0).expect("sel b");
            let (out_r0, out_r1) = emit_chunk(context, a0_p, a1_p, b_p, phi_r0, phi_r1);
            context.module.branch(continue_lbl).expect("br continue");

            context
                .module
                .begin_block(Some(continue_lbl))
                .expect("continue block");
            context
                .module
                .copy_object_with_id(acc_ty, next_r0_id, out_r0)
                .expect("copy r0");
            context
                .module
                .copy_object_with_id(acc_ty, next_r1_id, out_r1)
                .expect("copy r1");
            let iter_inc = context.module.i_add(u32_ty, iter, c_j[1]).expect("iadd");
            context
                .module
                .copy_object_with_id(u32_ty, next_iter_id, iter_inc)
                .expect("copy iter");
            let keep_going = context
                .module
                .u_less_than(bool_ty, next_iter_id, c_j[2])
                .expect("ult");
            context
                .module
                .branch_conditional(keep_going, header_lbl, merge_lbl, [])
                .expect("br cond");

            context
                .module
                .begin_block(Some(merge_lbl))
                .expect("merge block");
            (next_r0_id, next_r1_id)
        }
        NativeHmmaLoopMode::Unrolled => {
            let mut r0 = init_r0;
            let mut r1 = init_r1;
            for chunk in 0..chunks {
                let a0_p = arg_u32(context, chunk * 2);
                let a1_p = arg_u32(context, chunk * 2 + 1);
                let b_p = arg_u32(context, a_regs + chunk);
                (r0, r1) = emit_chunk(context, a0_p, a1_p, b_p, r0, r1);
            }
            (r0, r1)
        }
    };

    let ret_scalar = function.return_type & !AggregateType::ELEMENT_COUNT_MASK;
    let ret_scalar_ty = context.get_type(ret_scalar, 1);
    let ret_vec_ty = context.get_type(function.return_type, 1);

    let ret_val = if f32_acc {
        let d0 = context
            .module
            .composite_extract(f32_ty, acc_r0, [0])
            .expect("ext d0");
        let d1 = context
            .module
            .composite_extract(f32_ty, acc_r0, [1])
            .expect("ext d1");
        let d2 = context
            .module
            .composite_extract(f32_ty, acc_r1, [0])
            .expect("ext d2");
        let d3 = context
            .module
            .composite_extract(f32_ty, acc_r1, [1])
            .expect("ext d3");
        let elems =
            [d0, d1, d2, d3].map(|v| context.bitcast_if_needed(ret_scalar, AggregateType::FP32, v));
        context
            .module
            .composite_construct(ret_vec_ty, elems)
            .expect("ret vec4")
    } else {
        let (h0, h1) = if internal_f32 {
            (
                context.module.f_convert(f16v2_ty, acc_r0).expect("fcvt r0"),
                context.module.f_convert(f16v2_ty, acc_r1).expect("fcvt r1"),
            )
        } else {
            (acc_r0, acc_r1)
        };
        let r0 = context
            .module
            .bitcast(ret_scalar_ty, h0)
            .expect("bitcast r0");
        let r1 = context
            .module
            .bitcast(ret_scalar_ty, h1)
            .expect("bitcast r1");
        context
            .module
            .composite_construct(ret_vec_ty, [r0, r1])
            .expect("ret vec2")
    };

    context.module.ret_value(ret_val).expect("ret_value");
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
                [context.definitions.threads_per_input_primitive.max(1) as u32],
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

            if context.uses_interlock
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

struct PendingHmmaCall {
    dest_id: NodeId,
    dest_var_type: AggregateType,
    arg_words: Vec<spv_generator::Word>,
}

fn is_batchable_hmma_name(name: &str) -> bool {
    matches!(
        name,
        "Hmma1688F16" | "Hmma16816F16" | "Hmma1688F32" | "Hmma16816F32"
    )
}

const fn aggregate_elem_count(ty: AggregateType) -> usize {
    match ty.bits() & AggregateType::ELEMENT_COUNT_MASK.bits() {
        x if x == AggregateType::VECTOR2.bits() => 2,
        x if x == AggregateType::VECTOR3.bits() => 3,
        x if x == AggregateType::VECTOR4.bits() => 4,
        _ => 1,
    }
}

fn store_local_assignment(
    context: &mut CodeGenContext<'_>,
    dest_id: NodeId,
    value: spv_generator::Word,
    val_type: AggregateType,
) {
    if context.is_ssa_local(dest_id) {
        context.set_ssa_local_value(dest_id, value, val_type);
    } else {
        let ptr = context.get_local_pointer(dest_id);
        context.module.store(ptr, value, None).expect("store");
    }
}

/// Returns `true` if `node` reads any local in `pending_dests` or performs an
/// operation with side effects / control flow / barriers that must not be
/// reordered across pending `Hmma*` calls.
fn ast_conflicts_with_hmma_batch(
    arena: &AstArena,
    node: NodeId,
    pending_dests: &std::collections::HashSet<NodeId>,
) -> bool {
    match arena.get(node) {
        AstNodeData::Operand(op) => {
            op.op_type == OperandType::LocalVariable && pending_dests.contains(&node)
        }
        AstNodeData::Operation {
            inst,
            sources,
            sources_count,
            ..
        } => {
            let opc = inst.opcode();
            if opc == Instruction::STORE.opcode()
                || opc == Instruction::CALL.opcode()
                || opc == Instruction::BARRIER.opcode()
                || opc == Instruction::MEMORY_BARRIER.opcode()
                || opc == Instruction::IMAGE_STORE.opcode()
                || opc == Instruction::IMAGE_ATOMIC.opcode()
                || opc == Instruction::DISCARD.opcode()
                || opc == Instruction::DEMOTE.opcode()
                || opc == Instruction::RETURN.opcode()
                || opc == Instruction::BRANCH.opcode()
                || opc == Instruction::BRANCH_IF_TRUE.opcode()
                || opc == Instruction::BRANCH_IF_FALSE.opcode()
                || opc == Instruction::LOOP_BREAK.opcode()
                || opc == Instruction::LOOP_CONTINUE.opcode()
                || opc == Instruction::EMIT_VERTEX.opcode()
                || opc == Instruction::END_PRIMITIVE.opcode()
                || inst.is_atomic()
            {
                return true;
            }
            for &src in &sources[..(*sources_count).min(sources.len())] {
                if ast_conflicts_with_hmma_batch(arena, src, pending_dests) {
                    return true;
                }
            }
            false
        }
        AstNodeData::TextureOperation { .. }
        | AstNodeData::Block { .. }
        | AstNodeData::Assignment { .. } => true,
        AstNodeData::Comment(_) => false,
    }
}

fn try_match_batchable_hmma(
    context: &CodeGenContext<'_>,
    child: NodeId,
) -> Option<(NodeId, AggregateType, usize, Vec<NodeId>)> {
    context.hmma_batch_scratch?;
    let AstNodeData::Assignment {
        destination,
        source,
    } = context.arena.get(child)
    else {
        return None;
    };
    let dest_id = *destination;
    let src_id = *source;
    let dest_data = context.arena.operand(dest_id);
    if dest_data.op_type != OperandType::LocalVariable {
        return None;
    }
    let AstNodeData::Operation {
        inst,
        sources,
        sources_count,
        ..
    } = context.arena.get(src_id)
    else {
        return None;
    };
    if inst.opcode() != Instruction::CALL.opcode() {
        return None;
    }
    let slice = &sources[..(*sources_count).min(sources.len())];
    let first = *slice.first()?;
    let func_index = context.arena.operand(first).value as usize;
    let (function, _) = context.get_function(func_index);
    if !is_batchable_hmma_name(&function.name)
        || !function.out_arguments.is_empty()
        || function.in_arguments.len() > 10
        || slice.len() != function.in_arguments.len() + 1
    {
        return None;
    }
    let ret_count = aggregate_elem_count(function.return_type);
    if ret_count != 2 && ret_count != 4 {
        return None;
    }
    Some((dest_id, dest_data.var_type, func_index, slice[1..].to_vec()))
}

fn flush_hmma_batch(
    context: &mut CodeGenContext<'_>,
    pending_func: &mut Option<usize>,
    pending_calls: &mut Vec<PendingHmmaCall>,
    pending_dests: &mut std::collections::HashSet<NodeId>,
) {
    if pending_calls.is_empty() {
        return;
    }
    let func_index = pending_func.take().expect("pending_func");
    let calls = std::mem::take(pending_calls);
    pending_dests.clear();

    let (function, spv_func) = context.get_function(func_index).clone();
    let ret_type = function.return_type;
    let rt = context.get_type(ret_type, 1);

    if calls.len() == 1 {
        let call = &calls[0];
        let raw = context
            .module
            .function_call(rt, spv_func, &call.arg_words)
            .expect("function_call");
        let val = context.bitcast_if_needed(call.dest_var_type, ret_type, raw);
        store_local_assignment(context, call.dest_id, val, call.dest_var_type);
        return;
    }

    let scratch = context.hmma_batch_scratch.expect("hmma_batch_scratch");
    let u32_ty = context.type_u32();
    let bool_ty = context.module.type_bool();
    let in_count = function.in_arguments.len();
    let ret_count = aggregate_elem_count(ret_type);
    let ret_scalar = ret_type.element_type();
    let ret_scalar_ty = context.get_type(ret_scalar, 1);

    // 1. Pack each queued call's already-evaluated SSA arguments into the
    //    reusable function-scope scratch arrays.
    for (k, call) in calls.iter().enumerate() {
        let ck = context.module.constant_bit32(u32_ty, k as u32);
        for (a, &arg_w) in call.arg_words.iter().enumerate() {
            let as_u32 =
                context.bitcast_if_needed(AggregateType::U32, function.in_arguments[a], arg_w);
            let ptr = context
                .module
                .access_chain(scratch.ptr_u32, scratch.arg_arrs[a], [ck])
                .expect("ac batch arg store");
            context
                .module
                .store(ptr, as_u32, None)
                .expect("store batch arg");
        }
    }

    // 2. Emit ONE `DontUnroll` loop executing all `calls.len()` invocations
    //    through a single `OpFunctionCall`, preventing driver inlining blowup.
    let preheader_lbl = context.new_block();
    let header_lbl = context.module.id();
    let body_lbl = context.module.id();
    let continue_lbl = context.module.id();
    let merge_lbl = context.module.id();
    let next_i_id = context.module.id();
    let c0 = context.module.constant_bit32(u32_ty, 0);
    let c1 = context.module.constant_bit32(u32_ty, 1);
    let cn = context.module.constant_bit32(u32_ty, calls.len() as u32);

    context.module.branch(header_lbl).expect("br batch hdr");
    context
        .module
        .begin_block(Some(header_lbl))
        .expect("blk batch hdr");
    let idx = context
        .module
        .phi(u32_ty, [(c0, preheader_lbl), (next_i_id, continue_lbl)])
        .expect("phi batch idx");
    context
        .module
        .loop_merge(merge_lbl, continue_lbl, spirv::LoopControl::DONT_UNROLL)
        .expect("batch loop_merge");
    context.module.branch(body_lbl).expect("br batch body");

    context
        .module
        .begin_block(Some(body_lbl))
        .expect("blk batch body");
    context.push_value_scope();
    let mut loop_args = Vec::with_capacity(in_count);
    for a in 0..in_count {
        let ptr = context
            .module
            .access_chain(scratch.ptr_u32, scratch.arg_arrs[a], [idx])
            .expect("ac batch arg load");
        let raw_u32 = context
            .module
            .load(u32_ty, ptr, None)
            .expect("load batch arg");
        let typed =
            context.bitcast_if_needed(function.in_arguments[a], AggregateType::U32, raw_u32);
        loop_args.push(typed);
    }
    let res_vec = context
        .module
        .function_call(rt, spv_func, &loop_args)
        .expect("batch hmma call");
    for e in 0..ret_count {
        let elem = context
            .module
            .composite_extract(ret_scalar_ty, res_vec, [e as u32])
            .expect("ext batch res");
        let as_u32 = context.bitcast_if_needed(AggregateType::U32, ret_scalar, elem);
        let ptr = context
            .module
            .access_chain(scratch.ptr_u32, scratch.res_arrs[e], [idx])
            .expect("ac batch res store");
        context
            .module
            .store(ptr, as_u32, None)
            .expect("store batch res");
    }
    context.pop_value_scope();
    context.module.branch(continue_lbl).expect("br batch cont");

    context
        .module
        .begin_block(Some(continue_lbl))
        .expect("blk batch cont");
    let inc = context.module.i_add(u32_ty, idx, c1).expect("batch inc");
    context
        .module
        .copy_object_with_id(u32_ty, next_i_id, inc)
        .expect("copy batch idx");
    let keep = context
        .module
        .u_less_than(bool_ty, next_i_id, cn)
        .expect("batch ult");
    context
        .module
        .branch_conditional(keep, header_lbl, merge_lbl, [])
        .expect("br batch cond");

    context
        .module
        .begin_block(Some(merge_lbl))
        .expect("blk batch merge");

    // 3. Unpack each call's result back into its destination local.
    for (k, call) in calls.iter().enumerate() {
        let ck = context.module.constant_bit32(u32_ty, k as u32);
        let mut elems = Vec::with_capacity(ret_count);
        for e in 0..ret_count {
            let ptr = context
                .module
                .access_chain(scratch.ptr_u32, scratch.res_arrs[e], [ck])
                .expect("ac batch res load");
            let raw_u32 = context
                .module
                .load(u32_ty, ptr, None)
                .expect("load batch res");
            let typed = context.bitcast_if_needed(ret_scalar, AggregateType::U32, raw_u32);
            elems.push(typed);
        }
        let vec_val = context
            .module
            .composite_construct(rt, elems)
            .expect("construct batch res");
        let val = context.bitcast_if_needed(call.dest_var_type, ret_type, vec_val);
        store_local_assignment(context, call.dest_id, val, call.dest_var_type);
    }
}

fn is_block_terminator(arena: &AstArena, node: NodeId) -> bool {
    if let AstNodeData::Operation { inst, .. } = arena.get(node) {
        let op = inst.opcode();
        return op == Instruction::DISCARD.bits()
            || op == Instruction::LOOP_BREAK.bits()
            || op == Instruction::LOOP_CONTINUE.bits()
            || op == Instruction::RETURN.bits();
    }
    false
}

fn generate_block(context: &mut CodeGenContext<'_>, block: NodeId) -> bool {
    enum ChildKind {
        Assign(NodeId, NodeId),
        Op,
        Noop,
        Block(AstBlockType),
    }

    context.push_value_scope();
    let children = context.arena.block_children(block);
    let mut pending_func: Option<usize> = None;
    let mut pending_calls: Vec<PendingHmmaCall> = Vec::new();
    let mut pending_dests: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    let mut block_terminated = false;

    for child in children {
        if let Some((dest_id, dest_var_type, func_index, arg_nodes)) =
            try_match_batchable_hmma(context, child)
        {
            let needs_flush = pending_func.is_some_and(|pf| pf != func_index)
                || pending_calls.len() >= super::context::HMMA_BATCH_MAX
                || pending_dests.contains(&dest_id)
                || arg_nodes
                    .iter()
                    .any(|&n| ast_conflicts_with_hmma_batch(context.arena, n, &pending_dests));
            if needs_flush {
                flush_hmma_batch(
                    context,
                    &mut pending_func,
                    &mut pending_calls,
                    &mut pending_dests,
                );
            }
            let in_arg_types = context.get_function(func_index).0.in_arguments.clone();
            let mut arg_words = Vec::with_capacity(arg_nodes.len());
            for (idx, &src_node) in arg_nodes.iter().enumerate() {
                arg_words.push(context.get(in_arg_types[idx], src_node));
            }
            pending_func = Some(func_index);
            pending_dests.insert(dest_id);
            pending_calls.push(PendingHmmaCall {
                dest_id,
                dest_var_type,
                arg_words,
            });
            continue;
        }

        let kind = match context.arena.get(child) {
            AstNodeData::Assignment {
                destination,
                source,
            } => ChildKind::Assign(*destination, *source),
            AstNodeData::Operation { .. } | AstNodeData::TextureOperation { .. } => ChildKind::Op,
            AstNodeData::Operand(_) | AstNodeData::Comment(_) => ChildKind::Noop,
            AstNodeData::Block { block_type, .. } => ChildKind::Block(*block_type),
        };
        if !pending_calls.is_empty() {
            let safe_to_defer = match kind {
                ChildKind::Assign(destination, source) => {
                    let dest_data = context.arena.operand(destination);
                    dest_data.op_type == OperandType::LocalVariable
                        && !pending_dests.contains(&destination)
                        && !ast_conflicts_with_hmma_batch(context.arena, source, &pending_dests)
                }
                ChildKind::Noop => true,
                ChildKind::Op | ChildKind::Block(_) => false,
            };
            if !safe_to_defer {
                flush_hmma_batch(
                    context,
                    &mut pending_func,
                    &mut pending_calls,
                    &mut pending_dests,
                );
            }
        }

        match kind {
            ChildKind::Assign(dest_id, src_id) => {
                let dest_data = context.arena.operand(dest_id);
                let var_type = dest_data.var_type;
                let op_type = dest_data.op_type;
                let dest_value = dest_data.value;
                match op_type {
                    OperandType::LocalVariable => {
                        if context.tracks_uniform_locals
                            && context.is_ssa_local(dest_id)
                            && super::instructions::is_trivially_uniform_index(context, src_id)
                        {
                            context.mark_uniform_ssa_local(dest_id);
                        }
                        if context.is_ssa_local(dest_id)
                            && var_type != AggregateType::BOOL
                            && var_type.size_in_bytes() == 4
                        {
                            if let Some(range) =
                                super::instructions::fp32_finite_bound(context, src_id)
                            {
                                context.mark_finite_fp32_ssa_local(dest_id, range);
                            }
                        }
                        if context.is_ssa_local(dest_id) && var_type != AggregateType::BOOL {
                            // Keep the producer's native 32/64-bit scalar type on
                            // SSA locals so we don't emit pointless producer -> local
                            // -> consumer bitcast round-trips.
                            let native = match context.arena.get(src_id) {
                                AstNodeData::Operation { .. }
                                | AstNodeData::TextureOperation { .. } => {
                                    let res = super::instructions::generate(context, src_id);
                                    Some((res.value.unwrap_or(0), res.result_type))
                                }
                                AstNodeData::Operand(o)
                                    if o.op_type == OperandType::LocalVariable =>
                                {
                                    context.get_ssa_local_raw(src_id)
                                }
                                _ => None,
                            };
                            if let Some((val, actual_ty)) = native {
                                if actual_ty != AggregateType::BOOL
                                    && actual_ty.size_in_bytes() == var_type.size_in_bytes()
                                {
                                    context.set_ssa_local_value(dest_id, val, actual_ty);
                                } else {
                                    let casted =
                                        context.bitcast_if_needed(var_type, actual_ty, val);
                                    context.set_ssa_local_value(dest_id, casted, var_type);
                                }
                            } else {
                                let src = context.get(var_type, src_id);
                                context.set_ssa_local_value(dest_id, src, var_type);
                            }
                        } else {
                            let src = context.get(var_type, src_id);
                            store_local_assignment(context, dest_id, src, var_type);
                        }
                    }
                    OperandType::Argument => {
                        let src = context.get(var_type, src_id);
                        let ptr = context.get_argument_pointer(dest_value as usize);
                        context.module.store(ptr, src, None).expect("store");
                    }
                    _ => panic!("unexpected assignment dest type {op_type:?}"),
                }
            }
            ChildKind::Op => {
                super::instructions::generate(context, child);
                if is_block_terminator(context.arena, child) {
                    block_terminated = true;
                    break;
                }
            }
            ChildKind::Noop => {
                // Operand/comment nodes need no codegen.
            }
            ChildKind::Block(block_type) => {
                // Nested block - handle if/dowhile/else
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
                        let child_terminated = generate_block(context, child);
                        finish_child_block(context, child, block, child_terminated);
                    }
                    AstBlockType::Main => {
                        if generate_block(context, child) {
                            block_terminated = true;
                            break;
                        }
                    }
                    AstBlockType::While => {
                        // While loops use the same pattern as do-while.
                        generate_do_while_block(context, child, block);
                    }
                }
            }
        }
    }

    flush_hmma_batch(
        context,
        &mut pending_func,
        &mut pending_calls,
        &mut pending_dests,
    );
    context.pop_value_scope();
    block_terminated
}

fn generate_if_block(context: &mut CodeGenContext<'_>, if_block: NodeId, merge_block: NodeId) {
    let condition_node = context
        .arena
        .block_condition(if_block)
        .expect("if condition");
    let condition = context.get(AggregateType::BOOL, condition_node);

    // Check for else block in O(1) via intrusive sibling link.
    let else_block = context.arena.next_sibling(if_block).filter(|&sib| {
        context.arena.is_block(sib)
            && matches!(
                context.arena.block_type(sib),
                AstBlockType::Else | AstBlockType::ElseIf
            )
    });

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
    let child_terminated = generate_block(context, if_block);
    finish_child_block(context, if_block, merge_block, child_terminated);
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

    let loop_ctrl = if context
        .current_function
        .as_ref()
        .is_some_and(|f| f.name.starts_with("Hmma") || f.name.starts_with("Imma"))
    {
        spirv::LoopControl::DONT_UNROLL
    } else {
        spirv::LoopControl::NONE
    };
    let merge_label = context.get_next_label(merge_block);
    context
        .module
        .loop_merge(merge_label, continue_target, loop_ctrl)
        .expect("loop merge");

    let first_label = context.get_first_label(loop_block);
    context.module.branch(first_label).expect("branch");

    context.enter_block(loop_block);
    let body_terminated = generate_block(context, loop_block);

    // Branch to continue target unless the loop body already ended with a
    // control-flow terminator (`break`, `continue`, `return`, `discard`).
    if !body_terminated {
        context.module.branch(continue_target).expect("branch");
    }
    context
        .module
        .begin_block(Some(continue_target))
        .expect("begin block");

    // `continue_target` does not dominate code after the loop when the body
    // can exit via `break`; isolate its value-reuse scope so CB loads/bitcasts
    // emitted here never leak into the parent merge block.
    context.push_value_scope();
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
    context.pop_value_scope();

    // Re-enter the parent merge block (mirrors C# `BlockLeft` after DoWhile).
    finish_child_block(context, loop_block, merge_block, body_terminated);
}

fn finish_child_block(
    context: &mut CodeGenContext<'_>,
    child: NodeId,
    parent: NodeId,
    child_terminated: bool,
) {
    let is_loop = matches!(
        context.arena.block_type(child),
        AstBlockType::DoWhile | AstBlockType::While
    );

    if !is_loop && !child_terminated {
        let next_label = context.get_next_label(parent);
        context.module.branch(next_label).expect("branch");
    }

    let has_else = context.has_else_sibling(child);
    if !has_else {
        context.enter_block(parent);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::spirv::bda_coherency::BdaCoherency;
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

    /// Splits a module into `(opcode, operands)` pairs.
    fn spirv_ops(bytes: &[u8]) -> Vec<(u32, Vec<u32>)> {
        validate_spirv(bytes);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut ops = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let len = (words[i] >> 16) as usize;
            ops.push((words[i] & 0xFFFF, words[i + 1..i + len].to_vec()));
            i += len;
        }
        ops
    }

    fn capabilities(ops: &[(u32, Vec<u32>)]) -> Vec<u32> {
        ops.iter()
            .filter(|(op, _)| *op == spirv::Op::Capability as u32)
            .map(|(_, args)| args[0])
            .collect()
    }

    fn subgroup_capabilities(ops: &[(u32, Vec<u32>)]) -> Vec<u32> {
        let mut caps = capabilities(ops);
        caps.retain(|cap| (61..=69).contains(cap));
        caps
    }

    fn alloc_const(arena: &mut AstArena, value: i32) -> NodeId {
        arena.alloc_operand(OperandType::Constant, value)
    }

    fn alloc_op(
        arena: &mut AstArena,
        inst: Instruction,
        storage_kind: StorageKind,
        sources: Vec<NodeId>,
    ) -> NodeId {
        let count = sources.len();
        arena.alloc_operation(inst, storage_kind, false, 0, sources, count)
    }

    /// Appends `local = source` to `block` and returns the new local.
    fn assign_local(
        arena: &mut AstArena,
        func: &mut crate::structured_ir::structured_function::StructuredFunction,
        var_type: AggregateType,
        source: NodeId,
    ) -> NodeId {
        let dst = arena.alloc_local(var_type);
        let asg = arena.alloc_assignment(dst, source);
        arena.block_add(func.main_block, asg);
        func.locals.insert(dst);
        dst
    }

    fn new_main(
        arena: &mut AstArena,
    ) -> crate::structured_ir::structured_function::StructuredFunction {
        crate::structured_ir::structured_function::StructuredFunction::new(
            arena.alloc_block(AstBlockType::Main, None),
            "main".to_string(),
            AggregateType::VOID,
            vec![],
            vec![],
        )
    }

    fn gen_compute(
        info: &mut StructuredProgramInfo,
        arena: &AstArena,
        props: &ShaderProperties,
        host: &HostCapabilities,
    ) -> Vec<(u32, Vec<u32>)> {
        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let usage = AttributeUsage::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: props,
            host_capabilities: host,
            target_api: TargetApi::Vulkan,
        };
        spirv_ops(&generate(info, arena, &params))
    }

    /// Declares constant buffer `binding` as `fields` consecutive `uvec4`s.
    fn add_vec4_constant_buffer(props: &mut ShaderProperties, binding: i32, fields: usize) {
        use crate::structured_ir::definitions::{
            BufferDefinition, BufferLayout, StructureField, StructureType,
        };
        let fields = (0..fields)
            .map(|i| {
                StructureField::new(
                    AggregateType::VECTOR4 | AggregateType::U32,
                    format!("f{i}"),
                    1,
                )
            })
            .collect();
        props.add_or_update_constant_buffer(BufferDefinition::new(
            BufferLayout::Std140,
            0,
            binding,
            format!("cb{binding}"),
            StructureType::new(fields),
        ));
    }

    #[test]
    fn subgroup_capabilities_match_emitted_instructions() {
        let ballot = spirv::Capability::GroupNonUniformBallot as u32;
        let shuffle = spirv::Capability::GroupNonUniformShuffle as u32;
        let relative = spirv::Capability::GroupNonUniformShuffleRelative as u32;
        let vote = spirv::Capability::GroupNonUniformVote as u32;
        let basic = spirv::Capability::GroupNonUniform as u32;
        let quad = spirv::Capability::GroupNonUniformQuad as u32;
        // (instruction, constant second operand, expected capability)
        let cases = [
            (None, false, None),
            (Some(Instruction::BALLOT), true, Some(ballot)),
            (Some(Instruction::VOTE_ALL), true, Some(vote)),
            (Some(Instruction::VOTE_ANY), true, Some(vote)),
            (Some(Instruction::VOTE_ALL_EQUAL), true, Some(vote)),
            (Some(Instruction::SHUFFLE), true, Some(ballot)),
            (Some(Instruction::SHUFFLE), false, Some(shuffle)),
            (Some(Instruction::SHUFFLE_XOR), true, Some(shuffle)),
            (Some(Instruction::SHUFFLE_UP), true, Some(relative)),
            (Some(Instruction::SHUFFLE_DOWN), true, Some(relative)),
            (Some(Instruction::SHUFFLE_QUAD_BROADCAST), true, Some(quad)),
            (Some(Instruction::SHUFFLE_QUAD_SWAP), true, Some(quad)),
            (Some(Instruction::SUBGROUP_BARRIER), true, Some(basic)),
        ];
        for (inst, const_operand, expected) in cases {
            let mut arena = AstArena::new();
            let mut func = new_main(&mut arena);
            if let Some(inst) = inst {
                if inst == Instruction::SUBGROUP_BARRIER {
                    let barrier = alloc_op(&mut arena, inst, StorageKind::None, vec![]);
                    arena.block_add(func.main_block, barrier);
                } else {
                    let value = alloc_const(&mut arena, 1);
                    // The direction of a quad swap is at most 2.
                    let mut operand = alloc_const(&mut arena, 2);
                    if !const_operand {
                        operand = assign_local(&mut arena, &mut func, AggregateType::U32, operand);
                    }
                    let is_shuffle = matches!(
                        inst,
                        Instruction::SHUFFLE
                            | Instruction::SHUFFLE_XOR
                            | Instruction::SHUFFLE_UP
                            | Instruction::SHUFFLE_DOWN
                            | Instruction::SHUFFLE_QUAD_BROADCAST
                            | Instruction::SHUFFLE_QUAD_SWAP
                    );
                    let (sources, var_type) = if is_shuffle {
                        (vec![value, operand], AggregateType::FP32)
                    } else if inst == Instruction::BALLOT {
                        (vec![value], AggregateType::U32)
                    } else {
                        (vec![value], AggregateType::BOOL)
                    };
                    let op = alloc_op(&mut arena, inst, StorageKind::None, sources);
                    assign_local(&mut arena, &mut func, var_type, op);
                }
            }
            let mut info = StructuredProgramInfo::new();
            info.functions.push(func);
            let ops = gen_compute(
                &mut info,
                &arena,
                &ShaderProperties::new(),
                &HostCapabilities::default(),
            );
            assert_eq!(
                subgroup_capabilities(&ops),
                expected.into_iter().collect::<Vec<_>>(),
                "{inst:?} (constant operand: {const_operand})"
            );
        }
    }

    #[test]
    fn subgroup_reductions_are_native_instructions() {
        for (inst, expected) in [
            (Instruction::ADD, spirv::Op::GroupNonUniformIAdd),
            (Instruction::MINIMUM, spirv::Op::GroupNonUniformSMin),
            (Instruction::MINIMUM_U32, spirv::Op::GroupNonUniformUMin),
            (Instruction::MAXIMUM, spirv::Op::GroupNonUniformSMax),
            (Instruction::MAXIMUM_U32, spirv::Op::GroupNonUniformUMax),
            (
                Instruction::BITWISE_AND,
                spirv::Op::GroupNonUniformBitwiseAnd,
            ),
            (Instruction::BITWISE_OR, spirv::Op::GroupNonUniformBitwiseOr),
            (
                Instruction::BITWISE_EXCLUSIVE_OR,
                spirv::Op::GroupNonUniformBitwiseXor,
            ),
        ] {
            let mut arena = AstArena::new();
            let mut func = new_main(&mut arena);
            let value = alloc_const(&mut arena, 1);
            let index = inst.opcode() as i32;
            let reduce = arena.alloc_operation(
                Instruction::SUBGROUP_REDUCE,
                StorageKind::None,
                false,
                index,
                vec![value],
                1,
            );
            assign_local(&mut arena, &mut func, AggregateType::U32, reduce);
            let mut info = StructuredProgramInfo::new();
            info.functions.push(func);
            let ops = gen_compute(
                &mut info,
                &arena,
                &ShaderProperties::new(),
                &HostCapabilities::default(),
            );
            let arithmetic = spirv::Capability::GroupNonUniformArithmetic as u32;
            assert_eq!(subgroup_capabilities(&ops), [arithmetic]);
            let reductions: Vec<_> = ops
                .iter()
                .filter(|(op, _)| *op == expected as u32)
                .collect();
            let &[(_, operands)] = reductions.as_slice() else {
                panic!("{inst:?}: {reductions:?}");
            };
            // The type, the result, the scope, the group operation and the value.
            assert_eq!(operands.len(), 5);
            assert_eq!(operands[3], spirv::GroupOperation::Reduce as u32);
        }
    }

    #[test]
    fn subgroup_built_ins_keep_their_capability() {
        for (io_variable, expected) in [
            (
                IoVariable::SubgroupLaneId,
                spirv::Capability::GroupNonUniform,
            ),
            (
                IoVariable::SubgroupEqMask,
                spirv::Capability::GroupNonUniformBallot,
            ),
        ] {
            let mut arena = AstArena::new();
            let func = new_main(&mut arena);
            let mut info = StructuredProgramInfo::new();
            info.functions.push(func);
            info.io_definitions
                .insert(IoDefinition::simple(StorageKind::Input, io_variable));
            let ops = gen_compute(
                &mut info,
                &arena,
                &ShaderProperties::new(),
                &HostCapabilities::default(),
            );
            assert_eq!(subgroup_capabilities(&ops), [expected as u32]);
        }
    }

    #[test]
    fn descriptor_index_is_non_uniform_unless_provably_uniform() {
        use crate::enums::{SamplerType, TextureFormat, TextureUsageFlags};
        use crate::ir::TextureFlags;
        use crate::structured_ir::TextureDefinition;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Index {
            Constant,
            ConstantBuffer,
            Input,
        }

        for index in [Index::Constant, Index::ConstantBuffer, Index::Input] {
            let mut arena = AstArena::new();
            let mut func = new_main(&mut arena);
            let mut info = StructuredProgramInfo::new();
            let mut props = ShaderProperties::new();
            add_vec4_constant_buffer(&mut props, 1, 1);
            props.add_or_update_image(TextureDefinition::new(
                3,
                0,
                16,
                false,
                "img0".to_string(),
                SamplerType::TEXTURE_2D,
                TextureFormat::R8G8B8A8Uint,
                TextureUsageFlags::empty(),
            ));

            let index_node = match index {
                Index::Constant => alloc_const(&mut arena, 2),
                Index::ConstantBuffer => {
                    // local = cb1.f0.y & 0xF
                    let sources = [1, 0, 1].map(|v| alloc_const(&mut arena, v)).to_vec();
                    let load = alloc_op(
                        &mut arena,
                        Instruction::LOAD,
                        StorageKind::ConstantBuffer,
                        sources,
                    );
                    let mask = alloc_const(&mut arena, 0xF);
                    let and = alloc_op(
                        &mut arena,
                        Instruction::BITWISE_AND,
                        StorageKind::None,
                        vec![load, mask],
                    );
                    assign_local(&mut arena, &mut func, AggregateType::S32, and)
                }
                Index::Input => {
                    info.io_definitions.insert(IoDefinition::simple(
                        StorageKind::Input,
                        IoVariable::GlobalId,
                    ));
                    let var = alloc_const(&mut arena, IoVariable::GlobalId as i32);
                    let component = alloc_const(&mut arena, 0);
                    let load = alloc_op(
                        &mut arena,
                        Instruction::LOAD,
                        StorageKind::Input,
                        vec![var, component],
                    );
                    assign_local(&mut arena, &mut func, AggregateType::U32, load)
                }
            };
            let x = alloc_const(&mut arena, 0);
            let y = alloc_const(&mut arena, 0);
            let image_load = arena.alloc_texture_operation(
                Instruction::IMAGE_LOAD,
                SamplerType::TEXTURE_2D,
                TextureFormat::R8G8B8A8Uint,
                TextureFlags::empty(),
                3,
                0,
                0,
                0,
                1,
                vec![index_node, x, y],
                3,
            );
            assign_local(&mut arena, &mut func, AggregateType::U32, image_load);
            info.functions.push(func);

            let host = HostCapabilities {
                supports_shader_non_uniform_indexing: true,
                ..HostCapabilities::default()
            };
            let ops = gen_compute(&mut info, &arena, &props, &host);
            let is_decorated = ops.iter().any(|(op, args)| {
                *op == spirv::Op::Decorate as u32 && args[1] == spirv::Decoration::NonUniform as u32
            });
            assert_eq!(is_decorated, index == Index::Input, "{index:?}");
            let has_dynamic_cap = capabilities(&ops)
                .contains(&(spirv::Capability::StorageImageArrayDynamicIndexing as u32));
            assert_eq!(has_dynamic_cap, index == Index::ConstantBuffer, "{index:?}");
        }
    }

    #[test]
    fn bda_loads_near_one_base_share_a_page_walk() {
        const FUNCTION: u32 = spirv::Op::Function as u32;
        const FUNCTION_CALL: u32 = spirv::Op::FunctionCall as u32;

        // Offsets from a common base, and the number of page walks expected.
        for (offsets, expected_walks) in [
            (&[0, 4, 8, 12][..], 1),
            (&[0, 0x2000][..], 2),
            (&[16, 0x2000, 0x2004, 20][..], 2),
        ] {
            let mut arena = AstArena::new();
            let mut func = new_main(&mut arena);
            let mut props = ShaderProperties::new();
            add_vec4_constant_buffer(&mut props, 1, 1);
            add_vec4_constant_buffer(
                &mut props,
                crate::constants::SUPPORT_BUFFER_BINDING as i32,
                crate::constants::support_buffer_field::BDA_PAGE_TABLE_ADDR as usize + 1,
            );

            let sources = [1, 0, 0].map(|v| alloc_const(&mut arena, v)).to_vec();
            let load = alloc_op(
                &mut arena,
                Instruction::LOAD,
                StorageKind::ConstantBuffer,
                sources,
            );
            let base = assign_local(&mut arena, &mut func, AggregateType::U32, load);
            for &offset in offsets {
                let offset = alloc_const(&mut arena, offset);
                let add = alloc_op(
                    &mut arena,
                    Instruction::ADD,
                    StorageKind::None,
                    vec![base, offset],
                );
                let lo = assign_local(&mut arena, &mut func, AggregateType::S32, add);
                let callee = alloc_const(&mut arena, 1);
                let hi = alloc_const(&mut arena, 0);
                let call = alloc_op(
                    &mut arena,
                    Instruction::CALL,
                    StorageKind::None,
                    vec![callee, lo, hi],
                );
                assign_local(&mut arena, &mut func, AggregateType::S32, call);
            }

            let mut info = StructuredProgramInfo::new();
            info.functions.push(func);
            let placeholder = arena.alloc_block(AstBlockType::Main, None);
            info.functions.push(
                crate::structured_ir::structured_function::StructuredFunction::new(
                    placeholder,
                    "BdaGlobalLoad32".to_string(),
                    AggregateType::S32,
                    vec![AggregateType::S32, AggregateType::S32],
                    vec![],
                ),
            );
            let host = HostCapabilities {
                supports_buffer_device_address: true,
                ..HostCapabilities::default()
            };
            let ops = gen_compute(&mut info, &arena, &props, &host);

            // `main` is the first function; helpers are told apart by result type.
            let functions: Vec<usize> = (0..ops.len()).filter(|&i| ops[i].0 == FUNCTION).collect();
            let has_access = offsets.len() > expected_walks;
            let expected_fns = if has_access { 5 } else { 3 };
            assert_eq!(
                functions.len(),
                expected_fns,
                "main, walk, direct access (plus access and cold walk when reusing page)"
            );
            let u64_ty = ops
                .iter()
                .find(|(op, args)| *op == spirv::Op::TypeInt as u32 && args[1] == 64)
                .expect("u64 type")
                .1[0];
            let main_calls: Vec<u32> = ops[functions[0]..functions[1]]
                .iter()
                .filter(|(op, _)| *op == FUNCTION_CALL)
                .map(|(_, args)| args[0])
                .collect();
            let walks = main_calls.iter().filter(|&&ty| ty == u64_ty).count();
            assert_eq!(walks, expected_walks, "{offsets:?}");
            assert_eq!(main_calls.len() - walks, offsets.len(), "{offsets:?}");

            // Only the page-crossing walk is kept out of line.
            let out_of_line = functions
                .iter()
                .filter(|&&i| ops[i].1[2] == spirv::FunctionControl::DONT_INLINE.bits())
                .count();
            assert_eq!(out_of_line, usize::from(has_access));
        }
    }

    #[test]
    fn vertex_per_vertex_omits_unused_cull_distance() {
        let mut arena = AstArena::new();
        let main_block = arena.alloc_block(AstBlockType::Main, None);
        let main_fn = crate::structured_ir::structured_function::StructuredFunction::new(
            main_block,
            "main".to_string(),
            AggregateType::VOID,
            vec![],
            vec![],
        );
        let mut info = StructuredProgramInfo::new();
        info.functions.push(main_fn);

        let usage = AttributeUsage::new();
        let defs = ShaderDefinitions::graphics(
            ShaderStage::Vertex,
            crate::program::GpuGraphicsState::default(),
            false,
            0,
            crate::enums::OutputTopology::PointList,
            0,
        );
        let props = ShaderProperties::new();
        let host = HostCapabilities::default();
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
        let mut i = 5;
        let mut has_clip_cap = false;
        let mut has_cull_cap = false;
        let mut has_clip_builtin = false;
        let mut has_cull_builtin = false;
        while i < words.len() {
            let op = (words[i] & 0xFFFF) as u16;
            let len = (words[i] >> 16) as usize;
            let args = &words[i + 1..i + len];
            // OpCapability = 17
            if op == 17 && args.first() == Some(&(spirv::Capability::ClipDistance as u32)) {
                has_clip_cap = true;
            }
            if op == 17 && args.first() == Some(&(spirv::Capability::CullDistance as u32)) {
                has_cull_cap = true;
            }
            // OpMemberDecorate = 72: [type, member, decoration, literal...]
            if op == 72 && args.len() >= 4 && args[2] == spirv::Decoration::BuiltIn as u32 {
                if args[3] == spirv::BuiltIn::ClipDistance as u32 {
                    has_clip_builtin = true;
                }
                if args[3] == spirv::BuiltIn::CullDistance as u32 {
                    has_cull_builtin = true;
                }
            }
            i += len;
        }
        assert!(
            has_clip_cap,
            "vertex SPIR-V should keep ClipDistance capability"
        );
        assert!(
            has_clip_builtin,
            "gl_PerVertex should declare BuiltIn::ClipDistance"
        );
        assert!(
            !has_cull_cap && !has_cull_builtin,
            "gl_PerVertex must not declare unused CullDistance (Clip[8]+Cull[1]=9 exceeds maxCombinedClipAndCullDistances=8)"
        );
    }

    fn add_u32_storage_buffer(
        props: &mut ShaderProperties,
        binding: i32,
        flags: crate::enums::BufferUsageFlags,
    ) {
        use crate::structured_ir::definitions::{
            BufferDefinition, BufferLayout, StructureField, StructureType,
        };
        let st = StructureType::new(vec![StructureField::new(
            AggregateType::ARRAY | AggregateType::U32,
            "data".to_owned(),
            0,
        )]);
        props.add_or_update_storage_buffer(
            BufferDefinition::new(BufferLayout::Std430, 1, binding, format!("sb{binding}"), st)
                .with_flags(flags),
        );
    }

    fn var_id_by_name(ops: &[(u32, Vec<u32>)], target_name: &str) -> u32 {
        ops.iter()
            .find_map(|(op, args)| {
                if *op != spirv::Op::Name as u32 || args.len() < 2 {
                    return None;
                }
                let mut bytes = Vec::new();
                for &w in &args[1..] {
                    for b in w.to_le_bytes() {
                        if b == 0 {
                            break;
                        }
                        bytes.push(b);
                    }
                }
                (bytes == target_name.as_bytes()).then_some(args[0])
            })
            .unwrap_or_else(|| panic!("variable `{target_name}` not found"))
    }

    fn has_decoration(ops: &[(u32, Vec<u32>)], id: u32, dec: spirv::Decoration) -> bool {
        ops.iter().any(|(op, args)| {
            *op == spirv::Op::Decorate as u32
                && args.len() >= 2
                && args[0] == id
                && args[1] == dec as u32
        })
    }

    fn extensions(ops: &[(u32, Vec<u32>)]) -> Vec<String> {
        ops.iter()
            .filter(|(op, _)| *op == spirv::Op::Extension as u32)
            .map(|(_, args)| {
                let mut bytes = Vec::new();
                for &w in args {
                    for b in w.to_le_bytes() {
                        if b == 0 {
                            break;
                        }
                        bytes.push(b);
                    }
                }
                String::from_utf8(bytes).expect("utf8 ext")
            })
            .collect()
    }

    #[test]
    fn readonly_ssbo_and_images_emit_nonwritable_and_restrict_safely() {
        use crate::enums::{BufferUsageFlags, SamplerType, TextureFormat, TextureUsageFlags};
        use crate::ir::TextureFlags;
        use crate::structured_ir::TextureDefinition;

        let mut arena = AstArena::new();
        let mut func = new_main(&mut arena);
        let mut props = ShaderProperties::new();

        // sb0: read-only, sb1: written via AST store, sb2: written via BufferUsageFlags::WRITE.
        add_u32_storage_buffer(&mut props, 0, BufferUsageFlags::NONE);
        add_u32_storage_buffer(&mut props, 1, BufferUsageFlags::NONE);
        add_u32_storage_buffer(&mut props, 2, BufferUsageFlags::WRITE);

        let b1 = alloc_const(&mut arena, 1);
        let f0 = alloc_const(&mut arena, 0);
        let idx0 = alloc_const(&mut arena, 0);
        let val = alloc_const(&mut arena, 42);
        let store_sb1 = alloc_op(
            &mut arena,
            Instruction::STORE,
            StorageKind::StorageBuffer,
            vec![b1, f0, idx0, val],
        );
        arena.block_add(func.main_block, store_sb1);

        // img_ro: read-only, img_wo_unknown: write-only Unknown format, img_atomic: atomic.
        props.add_or_update_image(TextureDefinition::new(
            3,
            0,
            1,
            false,
            "img_ro".to_owned(),
            SamplerType::TEXTURE_2D,
            TextureFormat::R8G8B8A8Uint,
            TextureUsageFlags::NONE,
        ));
        props.add_or_update_image(TextureDefinition::new(
            3,
            1,
            1,
            false,
            "img_wo_unknown".to_owned(),
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureUsageFlags::IMAGE_STORE,
        ));
        props.add_or_update_image(TextureDefinition::new(
            3,
            2,
            1,
            false,
            "img_atomic".to_owned(),
            SamplerType::TEXTURE_2D,
            TextureFormat::R32Uint,
            TextureUsageFlags::NONE,
        ));

        let x = alloc_const(&mut arena, 0);
        let y = alloc_const(&mut arena, 0);
        let img_load = arena.alloc_texture_operation(
            Instruction::IMAGE_LOAD,
            SamplerType::TEXTURE_2D,
            TextureFormat::R8G8B8A8Uint,
            TextureFlags::empty(),
            3,
            0,
            0,
            -1,
            1,
            vec![x, y],
            2,
        );
        assign_local(&mut arena, &mut func, AggregateType::U32, img_load);

        let r0 = alloc_const(&mut arena, 0);
        let img_store = arena.alloc_texture_operation(
            Instruction::IMAGE_STORE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::empty(),
            3,
            1,
            0,
            -1,
            0,
            vec![x, y, r0, r0, r0, r0],
            6,
        );
        arena.block_add(func.main_block, img_store);

        let img_atomic = arena.alloc_texture_operation(
            Instruction::IMAGE_ATOMIC,
            SamplerType::TEXTURE_2D,
            TextureFormat::R32Uint,
            TextureFlags::ADD,
            3,
            2,
            0,
            -1,
            0,
            vec![x, y, val],
            3,
        );
        assign_local(&mut arena, &mut func, AggregateType::U32, img_atomic);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        let ops = gen_compute(&mut info, &arena, &props, &HostCapabilities::default());

        let sb0_id = var_id_by_name(&ops, "sb0");
        let sb1_id = var_id_by_name(&ops, "sb1");
        let sb2_id = var_id_by_name(&ops, "sb2");
        assert!(has_decoration(&ops, sb0_id, spirv::Decoration::NonWritable));
        // It may alias the written ones.
        assert!(!has_decoration(&ops, sb0_id, spirv::Decoration::Restrict));
        assert!(!has_decoration(
            &ops,
            sb1_id,
            spirv::Decoration::NonWritable
        ));
        assert!(!has_decoration(&ops, sb1_id, spirv::Decoration::Restrict));
        assert!(!has_decoration(
            &ops,
            sb2_id,
            spirv::Decoration::NonWritable
        ));
        assert!(!has_decoration(&ops, sb2_id, spirv::Decoration::Restrict));

        let readonly_img_id = var_id_by_name(&ops, "img_ro");
        let writeonly_img_id = var_id_by_name(&ops, "img_wo_unknown");
        let atomic_img_id = var_id_by_name(&ops, "img_atomic");
        assert!(has_decoration(
            &ops,
            readonly_img_id,
            spirv::Decoration::NonWritable
        ));
        assert!(!has_decoration(
            &ops,
            readonly_img_id,
            spirv::Decoration::NonReadable
        ));
        assert!(!has_decoration(
            &ops,
            writeonly_img_id,
            spirv::Decoration::NonWritable
        ));
        assert!(has_decoration(
            &ops,
            writeonly_img_id,
            spirv::Decoration::NonReadable
        ));
        assert!(!has_decoration(
            &ops,
            atomic_img_id,
            spirv::Decoration::NonWritable
        ));
        assert!(!has_decoration(
            &ops,
            atomic_img_id,
            spirv::Decoration::NonReadable
        ));

        // Write-only Unknown image must emit StorageImageWriteWithoutFormat ONLY.
        let caps = capabilities(&ops);
        assert!(caps.contains(&(spirv::Capability::StorageImageWriteWithoutFormat as u32)));
        assert!(!caps.contains(&(spirv::Capability::StorageImageReadWithoutFormat as u32)));

        // Adding a BdaGlobalStore32 placeholder disables NonWritable/Restrict on sb0.
        let mut info_bda = StructuredProgramInfo::new();
        let placeholder_main = new_main(&mut arena);
        let placeholder_bda = arena.alloc_block(AstBlockType::Main, None);
        info_bda.functions.push(placeholder_main);
        info_bda.functions.push(
            crate::structured_ir::structured_function::StructuredFunction::new(
                placeholder_bda,
                "BdaGlobalStore32".to_owned(),
                AggregateType::VOID,
                vec![AggregateType::U32, AggregateType::U32, AggregateType::U32],
                vec![],
            ),
        );
        let mut props_bda = ShaderProperties::new();
        add_u32_storage_buffer(&mut props_bda, 0, BufferUsageFlags::NONE);
        let ops_bda = gen_compute(
            &mut info_bda,
            &arena,
            &props_bda,
            &HostCapabilities::default(),
        );
        let sb0_bda_id = var_id_by_name(&ops_bda, "sb0");
        assert!(!has_decoration(
            &ops_bda,
            sb0_bda_id,
            spirv::Decoration::NonWritable
        ));
        assert!(!has_decoration(
            &ops_bda,
            sb0_bda_id,
            spirv::Decoration::Restrict
        ));
    }

    fn gen_fragment(
        info: &mut StructuredProgramInfo,
        arena: &AstArena,
        supports_demote: bool,
    ) -> Vec<(u32, Vec<u32>)> {
        let host = HostCapabilities {
            supports_demote_to_helper_invocation: supports_demote,
            ..HostCapabilities::default()
        };
        let defs = graphics_defs(ShaderStage::Fragment);
        let usage = AttributeUsage::new();
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let bytes = generate(info, arena, &params);
        validate_spirv(&bytes);
        spirv_ops(&bytes)
    }

    /// Opcodes from the first `OpLabel` on, so of the function bodies.
    fn body_opcodes(ops: &[(u32, Vec<u32>)]) -> Vec<u32> {
        ops.iter()
            .map(|&(op, _)| op)
            .skip_while(|&op| op != spirv::Op::Label as u32)
            .collect()
    }

    fn declares_demote(ops: &[(u32, Vec<u32>)]) -> bool {
        let cap = capabilities(ops)
            .iter()
            .filter(|&&cap| cap == spirv::Capability::DemoteToHelperInvocation as u32)
            .count();
        let ext = extensions(ops)
            .iter()
            .filter(|ext| *ext == "SPV_EXT_demote_to_helper_invocation")
            .count();
        assert_eq!(cap, ext);
        assert!(cap <= 1);
        cap == 1
    }

    #[test]
    fn discard_demotes_and_returns_when_supported_and_kills_otherwise() {
        for supports_demote in [false, true] {
            let mut arena = AstArena::new();
            let func = new_main(&mut arena);
            let discard = alloc_op(
                &mut arena,
                Instruction::DISCARD,
                StorageKind::None,
                Vec::new(),
            );
            arena.block_add(func.main_block, discard);
            let mut info = StructuredProgramInfo::new();
            info.functions.push(func);

            let ops = gen_fragment(&mut info, &arena, supports_demote);
            let expected: &[spirv::Op] = if supports_demote {
                &[
                    spirv::Op::Label,
                    spirv::Op::DemoteToHelperInvocation,
                    spirv::Op::Return,
                    spirv::Op::FunctionEnd,
                ]
            } else {
                &[spirv::Op::Label, spirv::Op::Kill, spirv::Op::FunctionEnd]
            };
            let expected: Vec<u32> = expected.iter().map(|&op| op as u32).collect();
            assert_eq!(body_opcodes(&ops), expected);
            assert_eq!(declares_demote(&ops), supports_demote);
        }
    }

    #[test]
    fn demoted_fragments_run_the_code_after_the_branch() {
        let mut arena = AstArena::new();
        let mut func = new_main(&mut arena);
        let one = alloc_const(&mut arena, 1);
        let cond_value = alloc_op(
            &mut arena,
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            vec![one, one],
        );
        let cond = assign_local(&mut arena, &mut func, AggregateType::BOOL, cond_value);
        let if_block = arena.alloc_block(AstBlockType::If, Some(cond));
        let demote = alloc_op(
            &mut arena,
            Instruction::DEMOTE,
            StorageKind::None,
            Vec::new(),
        );
        arena.block_add(if_block, demote);
        arena.block_add(func.main_block, if_block);
        // The guest reads whether the fragment was killed.
        let kill_id = alloc_const(&mut arena, IoVariable::ThreadKill as i32);
        let is_killed = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::Input,
            vec![kill_id],
        );
        assign_local(&mut arena, &mut func, AggregateType::BOOL, is_killed);
        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        info.io_definitions.insert(IoDefinition::simple(
            StorageKind::Input,
            IoVariable::ThreadKill,
        ));

        let ops = gen_fragment(&mut info, &arena, true);
        assert!(declares_demote(&ops));
        let body = body_opcodes(&ops);
        assert!(!body.contains(&(spirv::Op::Kill as u32)));
        let demote_at = body
            .iter()
            .position(|&op| op == spirv::Op::DemoteToHelperInvocation as u32)
            .expect("demote");
        assert_eq!(body[demote_at + 1], spirv::Op::Branch as u32);
        assert_eq!(body[demote_at + 2], spirv::Op::Label as u32);
        // `BuiltIn::HelperInvocation` does not change when the fragment is demoted.
        assert!(body[demote_at..].contains(&(spirv::Op::IsHelperInvocationEXT as u32)));
        let returns = body
            .iter()
            .filter(|&&op| op == spirv::Op::Return as u32)
            .count();
        assert_eq!(returns, 1);
    }

    #[test]
    fn discard_of_a_helper_function_does_not_return_to_its_caller() {
        let mut arena = AstArena::new();
        let main = new_main(&mut arena);
        let helper = new_main(&mut arena);
        let discard = alloc_op(
            &mut arena,
            Instruction::DISCARD,
            StorageKind::None,
            Vec::new(),
        );
        arena.block_add(helper.main_block, discard);
        let mut info = StructuredProgramInfo::new();
        info.functions.push(main);
        info.functions.push(helper);

        let ops = gen_fragment(&mut info, &arena, true);
        assert!(!declares_demote(&ops));
        let body = body_opcodes(&ops);
        assert!(body.contains(&(spirv::Op::Kill as u32)));
        assert!(!body.contains(&(spirv::Op::DemoteToHelperInvocation as u32)));
    }

    #[test]
    fn unused_capabilities_and_interlock_extension_are_pruned_and_gated_on_use() {
        use crate::enums::{SamplerType, TextureFormat, TextureUsageFlags};
        use crate::ir::TextureFlags;
        use crate::structured_ir::TextureDefinition;

        let host = HostCapabilities {
            supports_shader_float64: true,
            supports_fragment_shader_interlock: true,
            ..HostCapabilities::default()
        };

        // 1) Minimal fragment shader must NOT emit pruned capabilities or interlock ext.
        let mut arena = AstArena::new();
        let func = new_main(&mut arena);
        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        let defs = graphics_defs(ShaderStage::Fragment);
        let usage = AttributeUsage::new();
        let props = ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let ops = spirv_ops(&generate(&mut info, &arena, &params));
        let caps = capabilities(&ops);
        for forbidden in [
            spirv::Capability::Float64,
            spirv::Capability::ImageBuffer,
            spirv::Capability::ImageGatherExtended,
            spirv::Capability::ImageQuery,
            spirv::Capability::SampledBuffer,
            spirv::Capability::FragmentShaderPixelInterlockEXT,
        ] {
            assert!(
                !caps.contains(&(forbidden as u32)),
                "minimal fragment shader should not declare {forbidden:?}"
            );
        }
        assert!(
            !extensions(&ops)
                .iter()
                .any(|e| e == "SPV_EXT_fragment_shader_interlock"),
            "minimal fragment shader must not declare SPV_EXT_fragment_shader_interlock"
        );

        // 2) Fragment shader with FSI_BEGIN/FSI_END, FP64, ImageQuery (x+y coalesced),
        //    SampledBuffer, ImageBuffer, and Gather+OFFSETS emits each exact capability once.
        let mut arena2 = AstArena::new();
        let mut func2 = new_main(&mut arena2);
        let fsi_b = alloc_op(
            &mut arena2,
            Instruction::FSI_BEGIN,
            StorageKind::None,
            vec![],
        );
        let fsi_e = alloc_op(&mut arena2, Instruction::FSI_END, StorageKind::None, vec![]);
        arena2.block_add(func2.main_block, fsi_b);
        let c1f = alloc_const(&mut arena2, 1.0_f32.to_bits() as i32);
        let to_f64 = alloc_op(
            &mut arena2,
            Instruction::CONVERT_FP32_TO_FP64,
            StorageKind::None,
            vec![c1f],
        );
        assign_local(&mut arena2, &mut func2, AggregateType::FP64, to_f64);

        // Two TEXTURE_QUERY_SIZE calls (axis 0 and axis 1) on the same 2D texture.
        let lod0 = alloc_const(&mut arena2, 0);
        let qx = arena2.alloc_texture_operation(
            Instruction::TEXTURE_QUERY_SIZE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::empty(),
            2,
            0,
            0,
            -1,
            0,
            vec![lod0],
            1,
        );
        let qy = arena2.alloc_texture_operation(
            Instruction::TEXTURE_QUERY_SIZE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::empty(),
            2,
            0,
            0,
            -1,
            1,
            vec![lod0],
            1,
        );
        assign_local(&mut arena2, &mut func2, AggregateType::S32, qx);
        assign_local(&mut arena2, &mut func2, AggregateType::S32, qy);

        // Gather with dynamic offset triggers ImageGatherExtended.
        let dyn_off = assign_local(&mut arena2, &mut func2, AggregateType::S32, lod0);
        let u0 = alloc_const(&mut arena2, 0.5_f32.to_bits() as i32);
        let gather_op = arena2.alloc_texture_operation(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::GATHER | TextureFlags::OFFSET,
            2,
            0,
            0,
            -1,
            0xF,
            vec![u0, u0, dyn_off, dyn_off, lod0],
            5,
        );
        assign_local(
            &mut arena2,
            &mut func2,
            AggregateType::FP32 | AggregateType::VECTOR4,
            gather_op,
        );
        arena2.block_add(func2.main_block, fsi_e);

        let mut props2 = ShaderProperties::new();
        props2.add_or_update_texture(TextureDefinition::simple(
            2,
            0,
            "t2d".to_owned(),
            SamplerType::TEXTURE_2D,
        ));
        props2.add_or_update_texture(TextureDefinition::simple(
            2,
            1,
            "tbuf".to_owned(),
            SamplerType::TEXTURE_BUFFER,
        ));
        props2.add_or_update_image(TextureDefinition::new(
            3,
            0,
            1,
            false,
            "ibuf".to_owned(),
            SamplerType::TEXTURE_BUFFER,
            TextureFormat::R32Uint,
            TextureUsageFlags::NONE,
        ));
        let mut info2 = StructuredProgramInfo::new();
        info2.functions.push(func2);
        let params2 = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props2,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let ops2 = spirv_ops(&generate(&mut info2, &arena2, &params2));
        let caps2 = capabilities(&ops2);
        for required in [
            spirv::Capability::Float64,
            spirv::Capability::ImageBuffer,
            spirv::Capability::ImageGatherExtended,
            spirv::Capability::ImageQuery,
            spirv::Capability::SampledBuffer,
            spirv::Capability::FragmentShaderPixelInterlockEXT,
        ] {
            let count = caps2.iter().filter(|&&c| c == required as u32).count();
            assert_eq!(count, 1, "expected exactly one {required:?}");
        }
        assert!(
            extensions(&ops2)
                .iter()
                .any(|e| e == "SPV_EXT_fragment_shader_interlock")
        );
        let query_size_lod_count = ops2
            .iter()
            .filter(|(op, _)| *op == spirv::Op::ImageQuerySizeLod as u32)
            .count();
        assert_eq!(
            query_size_lod_count, 1,
            "axis 0 and axis 1 size queries on the same texture must coalesce to one OpImageQuerySizeLod"
        );
    }

    #[test]
    fn images_without_a_format_have_integer_components_for_integer_textures() {
        use crate::enums::{SamplerType, TextureFormat};
        use crate::ir::TextureFlags;
        use crate::structured_ir::TextureDefinition;

        for (format, aggregate_type, expected_type) in [
            (TextureFormat::R32Uint, AggregateType::U32, Some([32, 0])),
            (TextureFormat::R32Sint, AggregateType::S32, Some([32, 1])),
            (TextureFormat::R32Float, AggregateType::FP32, None),
        ] {
            let format = format.to_unknown();
            let mut arena = AstArena::new();
            let mut func = new_main(&mut arena);
            let zero = alloc_const(&mut arena, 0);
            let access = |arena: &mut AstArena, inst, index, sources: Vec<NodeId>| {
                let count = sources.len();
                arena.alloc_texture_operation(
                    inst,
                    SamplerType::TEXTURE_2D,
                    format,
                    TextureFlags::empty(),
                    3,
                    0,
                    0,
                    -1,
                    index,
                    sources,
                    count,
                )
            };
            let load = access(&mut arena, Instruction::IMAGE_LOAD, 1, vec![zero; 2]);
            let store = access(&mut arena, Instruction::IMAGE_STORE, 0, vec![zero; 6]);
            assign_local(&mut arena, &mut func, aggregate_type, load);
            arena.block_add(func.main_block, store);

            let mut props = ShaderProperties::new();
            props.add_or_update_image(TextureDefinition::new(
                3,
                0,
                1,
                false,
                "img".to_owned(),
                SamplerType::TEXTURE_2D,
                format,
                TextureUsageFlags::IMAGE_STORE,
            ));
            let mut info = StructuredProgramInfo::new();
            info.functions.push(func);
            let ops = gen_compute(&mut info, &arena, &props, &HostCapabilities::default());

            let find = |op: spirv::Op, index: usize, id: Option<u32>| {
                ops.iter()
                    .find(|(o, args)| *o == op as u32 && id.is_none_or(|id| args[index] == id))
                    .map(|(_, args)| args.clone())
            };
            let image = find(spirv::Op::TypeImage, 0, None).expect("image type");
            assert_eq!(image[7], spirv::ImageFormat::Unknown as u32);
            let component_type = find(spirv::Op::TypeInt, 0, Some(image[1]));
            assert_eq!(
                component_type.as_ref().map(|ty| &ty[1..]),
                expected_type.as_ref().map(|ty| &ty[..])
            );
            if expected_type.is_none() {
                find(spirv::Op::TypeFloat, 0, Some(image[1])).expect("float type");
            }

            // The texels have to use the same type.
            let load = find(spirv::Op::ImageRead, 0, None).expect("load");
            let store = find(spirv::Op::ImageWrite, 0, None).expect("store");
            let stored = find(spirv::Op::CompositeConstruct, 1, Some(store[2])).expect("texel");
            for texel_type in [load[0], stored[0]] {
                let vector = find(spirv::Op::TypeVector, 0, Some(texel_type)).expect("vector type");
                assert_eq!(vector[1..], [image[1], 4]);
            }

            let caps = capabilities(&ops);
            assert!(caps.contains(&(spirv::Capability::StorageImageReadWithoutFormat as u32)));
            assert!(caps.contains(&(spirv::Capability::StorageImageWriteWithoutFormat as u32)));
        }
    }

    #[test]
    fn lod_queries_are_zero_outside_of_fragment_shaders() {
        use crate::enums::{SamplerType, TextureFormat};
        use crate::ir::TextureFlags;
        use crate::structured_ir::TextureDefinition;

        for (defs, is_queried) in [
            (graphics_defs(ShaderStage::Fragment), true),
            (graphics_defs(ShaderStage::Vertex), false),
            (
                ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1),
                false,
            ),
        ] {
            let mut arena = AstArena::new();
            let mut func = new_main(&mut arena);
            let coord = alloc_const(&mut arena, 0.5_f32.to_bits() as i32);
            let lod = arena.alloc_texture_operation(
                Instruction::LOD,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                TextureFlags::empty(),
                2,
                0,
                0,
                -1,
                1,
                vec![coord, coord],
                2,
            );
            let add = Instruction::FP32 | Instruction::ADD;
            let sum = alloc_op(&mut arena, add, StorageKind::None, vec![lod, coord]);
            assign_local(&mut arena, &mut func, AggregateType::FP32, sum);
            let mut info = StructuredProgramInfo::new();
            info.functions.push(func);

            let mut props = ShaderProperties::new();
            props.add_or_update_texture(TextureDefinition::simple(
                2,
                0,
                "t2d".to_owned(),
                SamplerType::TEXTURE_2D,
            ));
            let params = CodeGenParameters {
                attribute_usage: &AttributeUsage::new(),
                definitions: &defs,
                properties: &props,
                host_capabilities: &HostCapabilities::default(),
                target_api: TargetApi::Vulkan,
            };
            let bytes = generate(&mut info, &arena, &params);
            validate_spirv(&bytes);
            let ops = spirv_ops(&bytes);

            let queries = ops
                .iter()
                .filter(|(op, _)| *op == spirv::Op::ImageQueryLod as u32)
                .count();
            assert_eq!(queries, usize::from(is_queried), "{:?}", defs.stage);
            let capability = spirv::Capability::ImageQuery as u32;
            assert_eq!(capabilities(&ops).contains(&capability), is_queried);

            let mut sums = ops
                .iter()
                .filter(|(op, _)| *op == spirv::Op::FAdd as u32)
                .map(|(_, args)| args[2]);
            let lod_id = sums.next().expect("sum");
            let is_zero = ops.iter().any(|(op, args)| {
                *op == spirv::Op::Constant as u32 && args[1] == lod_id && args[2] == 0
            });
            assert_eq!(is_zero, !is_queried);
        }
    }

    #[test]
    fn uv_nan_guard_skipped_for_provably_finite_coords_and_kept_for_inputs() {
        use crate::enums::{SamplerType, TextureFormat};
        use crate::ir::TextureFlags;
        use crate::structured_ir::TextureDefinition;

        let make_sample_ops = |kind: &str| -> Vec<(u32, Vec<u32>)> {
            let mut arena = AstArena::new();
            let mut func = new_main(&mut arena);
            let mut info = StructuredProgramInfo::new();
            let mut props = ShaderProperties::new();
            props.add_or_update_texture(TextureDefinition::simple(
                2,
                0,
                "t2d".to_owned(),
                SamplerType::TEXTURE_2D,
            ));

            let (u, v) = match kind {
                "finite_const_and_clamp" => {
                    info.io_definitions.insert(IoDefinition::new(
                        StorageKind::Input,
                        IoVariable::UserDefined,
                        0,
                        0,
                    ));
                    let var = alloc_const(&mut arena, IoVariable::UserDefined as i32);
                    let loc = alloc_const(&mut arena, 0);
                    let comp = alloc_const(&mut arena, 0);
                    let raw_in = alloc_op(
                        &mut arena,
                        Instruction::LOAD,
                        StorageKind::Input,
                        vec![var, loc, comp],
                    );
                    let zero = alloc_const(&mut arena, 0.0_f32.to_bits() as i32);
                    let one = alloc_const(&mut arena, 1.0_f32.to_bits() as i32);
                    let clamped = alloc_op(
                        &mut arena,
                        Instruction::FP32 | Instruction::CLAMP,
                        StorageKind::None,
                        vec![raw_in, zero, one],
                    );
                    let clamped_l =
                        assign_local(&mut arena, &mut func, AggregateType::FP32, clamped);
                    let half = alloc_const(&mut arena, 0.5_f32.to_bits() as i32);
                    (clamped_l, half)
                }
                "user_input" => {
                    info.io_definitions.insert(IoDefinition::new(
                        StorageKind::Input,
                        IoVariable::UserDefined,
                        0,
                        0,
                    ));
                    let var = alloc_const(&mut arena, IoVariable::UserDefined as i32);
                    let loc = alloc_const(&mut arena, 0);
                    let c0 = alloc_const(&mut arena, 0);
                    let c1 = alloc_const(&mut arena, 1);
                    let u_in = alloc_op(
                        &mut arena,
                        Instruction::LOAD,
                        StorageKind::Input,
                        vec![var, loc, c0],
                    );
                    let v_in = alloc_op(
                        &mut arena,
                        Instruction::LOAD,
                        StorageKind::Input,
                        vec![var, loc, c1],
                    );
                    (u_in, v_in)
                }
                "nan_const" => {
                    let nan = alloc_const(&mut arena, f32::NAN.to_bits() as i32);
                    let half = alloc_const(&mut arena, 0.5_f32.to_bits() as i32);
                    (nan, half)
                }
                _ => unreachable!(),
            };

            let sample = arena.alloc_texture_operation(
                Instruction::TEXTURE_SAMPLE,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                TextureFlags::empty(),
                2,
                0,
                0,
                -1,
                0xF,
                vec![u, v],
                2,
            );
            assign_local(
                &mut arena,
                &mut func,
                AggregateType::FP32 | AggregateType::VECTOR4,
                sample,
            );
            info.functions.push(func);

            let defs = graphics_defs(ShaderStage::Fragment);
            let usage = AttributeUsage::new();
            let host = HostCapabilities::default();
            let params = CodeGenParameters {
                attribute_usage: &usage,
                definitions: &defs,
                properties: &props,
                host_capabilities: &host,
                target_api: TargetApi::Vulkan,
            };
            spirv_ops(&generate(&mut info, &arena, &params))
        };

        let ops_finite = make_sample_ops("finite_const_and_clamp");
        assert!(
            !ops_finite
                .iter()
                .any(|(op, _)| *op == spirv::Op::IsNan as u32),
            "provably finite UVs must skip OpIsNan"
        );
        assert!(
            !ops_finite
                .iter()
                .any(|(op, _)| *op == spirv::Op::Select as u32),
            "provably finite UVs must skip OpSelect"
        );

        let ops_input = make_sample_ops("user_input");
        assert!(
            ops_input
                .iter()
                .any(|(op, _)| *op == spirv::Op::IsNan as u32),
            "user-defined fragment inputs may be NaN and must retain OpIsNan guard"
        );

        let ops_nan = make_sample_ops("nan_const");
        assert!(
            ops_nan.iter().any(|(op, _)| *op == spirv::Op::IsNan as u32),
            "NaN constant UV must retain OpIsNan guard"
        );
    }

    #[test]
    fn shared_mem_bda_atomics_use_device_scope_and_acquire_release_uniform_semantics() {
        use crate::structured_ir::definitions::MemoryDefinition;

        let mut arena = AstArena::new();
        let mut func = new_main(&mut arena);
        let mut props = ShaderProperties::new();
        add_vec4_constant_buffer(
            &mut props,
            crate::constants::SUPPORT_BUFFER_BINDING as i32,
            crate::constants::support_buffer_field::SHARED_MEM_SCRATCH_ADDR as usize + 1,
        );
        // 12288 words = 48 KiB > host 32 KiB max -> triggers BDA shared memory spill.
        let smem_id = props.add_shared_memory(MemoryDefinition::new(
            "shared_memory".to_owned(),
            AggregateType::ARRAY | AggregateType::U32,
            12288,
        ));

        let bid = alloc_const(&mut arena, smem_id);
        let idx = alloc_const(&mut arena, 0);
        let v1 = alloc_const(&mut arena, 1);
        let v2 = alloc_const(&mut arena, 2);

        let add_op = alloc_op(
            &mut arena,
            Instruction::ATOMIC_ADD,
            StorageKind::SharedMemory,
            vec![bid, idx, v1],
        );
        assign_local(&mut arena, &mut func, AggregateType::U32, add_op);

        let cas_op = alloc_op(
            &mut arena,
            Instruction::ATOMIC_COMPARE_AND_SWAP,
            StorageKind::SharedMemory,
            vec![bid, idx, v1, v2],
        );
        assign_local(&mut arena, &mut func, AggregateType::U32, cas_op);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        let host = HostCapabilities {
            supports_buffer_device_address: true,
            maximum_compute_shared_memory_size: 32768,
            ..HostCapabilities::default()
        };
        let ops = gen_compute(&mut info, &arena, &props, &host);

        let const_u32 = |id: u32| -> u32 {
            ops.iter()
                .find_map(|(op, args)| {
                    (*op == spirv::Op::Constant as u32 && args.len() >= 3 && args[1] == id)
                        .then(|| args[2])
                })
                .expect("constant operand")
        };

        let expected_scope = spirv::Scope::Device as u32;
        let expected_equal_sem = (spirv::MemorySemantics::ACQUIRE_RELEASE
            | spirv::MemorySemantics::UNIFORM_MEMORY)
            .bits();
        let expected_unequal_sem =
            (spirv::MemorySemantics::ACQUIRE | spirv::MemorySemantics::UNIFORM_MEMORY).bits();

        // OpAtomicIAdd: [res_type, res_id, ptr, scope, semantics, value]
        let (_, add_args) = ops
            .iter()
            .find(|(op, _)| *op == spirv::Op::AtomicIAdd as u32)
            .expect("OpAtomicIAdd");
        assert_eq!(const_u32(add_args[3]), expected_scope);
        assert_eq!(const_u32(add_args[4]), expected_equal_sem);

        // OpAtomicCompareExchange: [res_type, res_id, ptr, scope, equal, unequal, val, cmp]
        let (_, cas_args) = ops
            .iter()
            .find(|(op, _)| *op == spirv::Op::AtomicCompareExchange as u32)
            .expect("OpAtomicCompareExchange");
        assert_eq!(const_u32(cas_args[3]), expected_scope);
        assert_eq!(const_u32(cas_args[4]), expected_equal_sem);
        assert_eq!(const_u32(cas_args[5]), expected_unequal_sem);
    }

    /// Computes total byte size of all `StorageClass::Workgroup` `OpVariable`s
    /// declared in a SPIR-V module.
    fn workgroup_variable_bytes(ops: &[(u32, Vec<u32>)]) -> u64 {
        let mut int_widths: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
        let mut float_widths: std::collections::HashMap<u32, u64> =
            std::collections::HashMap::new();
        let mut const_u32s: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
        let mut arrays: std::collections::HashMap<u32, (u32, u32)> =
            std::collections::HashMap::new();
        let mut ptr_targets: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();

        for (op, args) in ops {
            if *op == spirv::Op::TypeInt as u32 && args.len() >= 2 {
                int_widths.insert(args[0], u64::from(args[1]) / 8);
            } else if *op == spirv::Op::TypeFloat as u32 && args.len() >= 2 {
                float_widths.insert(args[0], u64::from(args[1]) / 8);
            } else if *op == spirv::Op::Constant as u32 && args.len() >= 3 {
                const_u32s.insert(args[1], u64::from(args[2]));
            } else if *op == spirv::Op::TypeArray as u32 && args.len() >= 3 {
                arrays.insert(args[0], (args[1], args[2]));
            } else if *op == spirv::Op::TypePointer as u32 && args.len() >= 3 {
                ptr_targets.insert(args[0], args[2]);
            }
        }

        let mut total = 0u64;
        for (op, args) in ops {
            if *op == spirv::Op::Variable as u32
                && args.len() >= 3
                && args[2] == spirv::StorageClass::Workgroup as u32
            {
                let elem_ty = ptr_targets[&args[0]];
                let bytes = if let Some(&(inner, len_id)) = arrays.get(&elem_ty) {
                    let elem_sz = int_widths
                        .get(&inner)
                        .or_else(|| float_widths.get(&inner))
                        .copied()
                        .unwrap_or(4);
                    elem_sz * const_u32s[&len_id]
                } else {
                    int_widths
                        .get(&elem_ty)
                        .or_else(|| float_widths.get(&elem_ty))
                        .copied()
                        .unwrap_or(4)
                };
                total += bytes;
            }
        }
        total
    }

    fn build_mkw_family1_ast(
        smem_words: i32,
    ) -> (AstArena, StructuredProgramInfo, ShaderProperties) {
        use crate::structured_ir::definitions::MemoryDefinition;

        let mut arena = AstArena::new();
        let mut func = new_main(&mut arena);
        let mut info = StructuredProgramInfo::new();
        info.io_definitions.insert(IoDefinition::simple(
            StorageKind::Input,
            IoVariable::ThreadId,
        ));

        let mut props = ShaderProperties::new();
        add_vec4_constant_buffer(
            &mut props,
            crate::constants::SUPPORT_BUFFER_BINDING as i32,
            crate::constants::support_buffer_field::SHARED_MEM_SCRATCH_ADDR as usize + 1,
        );
        add_vec4_constant_buffer(&mut props, 3, 1);
        let smem_id = props.add_shared_memory(MemoryDefinition::new(
            "shared_memory".to_owned(),
            AggregateType::ARRAY | AggregateType::U32,
            smem_words,
        ));

        let var_tid = alloc_const(&mut arena, IoVariable::ThreadId as i32);
        let c2 = alloc_const(&mut arena, 2);
        let ld_tz = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::Input,
            vec![var_tid, c2],
        );
        let tid_z = assign_local(&mut arena, &mut func, AggregateType::U32, ld_tz);

        let cb_srcs = [3, 0, 0].map(|v| alloc_const(&mut arena, v)).to_vec();
        let ld_dim = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::ConstantBuffer,
            cb_srcs,
        );
        let dim_z = assign_local(&mut arena, &mut func, AggregateType::U32, ld_dim);

        let cmp_ret = alloc_op(
            &mut arena,
            Instruction::COMPARE_GREATER_OR_EQUAL_U32,
            StorageKind::None,
            vec![tid_z, dim_z],
        );
        let if_ret = arena.alloc_block(AstBlockType::If, Some(cmp_ret));
        let ret = alloc_op(&mut arena, Instruction::RETURN, StorageKind::None, vec![]);
        arena.block_add(if_ret, ret);
        arena.block_add(func.main_block, if_ret);

        let z = assign_local(&mut arena, &mut func, AggregateType::U32, tid_z);

        let c_true = alloc_const(&mut arena, 1);
        let lp = arena.alloc_block(AstBlockType::DoWhile, Some(c_true));

        let sm_c = alloc_const(&mut arena, smem_id);
        let c0 = alloc_const(&mut arena, 0);
        let c1 = alloc_const(&mut arena, 1);
        let c4 = alloc_const(&mut arena, 4);

        let st1 = alloc_op(
            &mut arena,
            Instruction::STORE,
            StorageKind::SharedMemory,
            vec![sm_c, tid_z, z],
        );
        arena.block_add(lp, st1);

        let b1 = alloc_op(&mut arena, Instruction::BARRIER, StorageKind::None, vec![]);
        arena.block_add(lp, b1);

        let cmp_z0 = alloc_op(
            &mut arena,
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            vec![tid_z, c0],
        );
        let if_z0 = arena.alloc_block(AstBlockType::If, Some(cmp_z0));
        let ld0 = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::SharedMemory,
            vec![sm_c, c0],
        );
        let tmp = arena.alloc_local(AggregateType::U32);
        func.locals.insert(tmp);
        let a_tmp = arena.alloc_assignment(tmp, ld0);
        arena.block_add(if_z0, a_tmp);
        let st2 = alloc_op(
            &mut arena,
            Instruction::STORE,
            StorageKind::SharedMemory,
            vec![sm_c, c1, tmp],
        );
        arena.block_add(if_z0, st2);
        arena.block_add(lp, if_z0);

        let b2 = alloc_op(&mut arena, Instruction::BARRIER, StorageKind::None, vec![]);
        arena.block_add(lp, b2);

        let ld1 = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::SharedMemory,
            vec![sm_c, c1],
        );
        let out_v = arena.alloc_local(AggregateType::U32);
        func.locals.insert(out_v);
        let a_out = arena.alloc_assignment(out_v, ld1);
        arena.block_add(lp, a_out);

        let z_next = alloc_op(&mut arena, Instruction::ADD, StorageKind::None, vec![z, c4]);
        let a_z = arena.alloc_assignment(z, z_next);
        arena.block_add(lp, a_z);

        let cmp_brk = alloc_op(
            &mut arena,
            Instruction::COMPARE_GREATER_OR_EQUAL_U32,
            StorageKind::None,
            vec![z, dim_z],
        );
        let if_brk = arena.alloc_block(AstBlockType::If, Some(cmp_brk));
        let brk = alloc_op(
            &mut arena,
            Instruction::LOOP_BREAK,
            StorageKind::None,
            vec![],
        );
        arena.block_add(if_brk, brk);
        arena.block_add(lp, if_brk);
        arena.block_add(func.main_block, lp);

        info.functions.push(func);
        (arena, info, props)
    }

    #[test]
    fn barrier_uniformization_mkw_family1_emits_uniform_spirv_barriers_and_native_wg_any() {
        let (mut arena, mut info, mut props) = build_mkw_family1_ast(1024);
        assert_eq!(
            crate::structured_ir::uniformity::demote_divergent_barriers(
                &mut info,
                &mut arena,
                &mut props,
                [8, 8, 4],
            ),
            crate::structured_ir::uniformity::BarrierDemotion::Rewritten
        );

        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 8, 8, 4);
        let usage = AttributeUsage::new();
        let host = HostCapabilities {
            supports_shader_barrier_divergence: false,
            supports_buffer_device_address: true,
            maximum_compute_shared_memory_size: 32768,
            ..HostCapabilities::default()
        };
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };

        // Both SPIR-V and GLSL must generate cleanly.
        let glsl = crate::codegen::glsl::generate(&info, &arena, &params);
        assert!(glsl.contains("shared uint ryu_wg_any;"));
        assert!(glsl.contains("atomicOr(ryu_wg_any, 1u)"));
        assert_eq!(glsl.matches('{').count(), glsl.matches('}').count());

        let ops = spirv_ops(&generate(&mut info, &arena, &params));
        let barrier_indices: Vec<usize> = ops
            .iter()
            .enumerate()
            .filter_map(|(i, (op, _))| (*op == spirv::Op::ControlBarrier as u32).then_some(i))
            .collect();
        assert_eq!(
            barrier_indices.len(),
            5,
            "all 5 uniformized OpControlBarriers must be emitted"
        );
        let last_barrier_idx = *barrier_indices.last().unwrap();
        let first_return_idx = ops
            .iter()
            .position(|(op, _)| *op == spirv::Op::Return as u32)
            .expect("OpReturn");
        assert!(
            first_return_idx > last_barrier_idx,
            "no OpReturn may precede any OpControlBarrier"
        );

        let const_u32 = |id: u32| -> u32 {
            ops.iter()
                .find_map(|(op, args)| {
                    (*op == spirv::Op::Constant as u32 && args.len() >= 3 && args[1] == id)
                        .then(|| args[2])
                })
                .expect("constant operand")
        };
        let (_, atom_args) = ops
            .iter()
            .find(|(op, _)| *op == spirv::Op::AtomicOr as u32)
            .expect("OpAtomicOr on ryu_wg_any");
        assert_eq!(const_u32(atom_args[3]), spirv::Scope::Workgroup as u32);
        assert_eq!(const_u32(atom_args[4]), spirv::MemorySemantics::NONE.bits());
        assert_eq!(workgroup_variable_bytes(&ops), 4096 + 4);
    }

    #[test]
    fn barrier_uniformization_mkw_family2_spills_48kib_smem_and_preserves_barrier() {
        use crate::enums::BufferUsageFlags;
        use crate::structured_ir::definitions::MemoryDefinition;

        let mut arena = AstArena::new();
        let mut func = new_main(&mut arena);
        let mut info = StructuredProgramInfo::new();
        info.io_definitions.insert(IoDefinition::simple(
            StorageKind::Input,
            IoVariable::GlobalId,
        ));

        let mut props = ShaderProperties::new();
        add_vec4_constant_buffer(
            &mut props,
            crate::constants::SUPPORT_BUFFER_BINDING as i32,
            crate::constants::support_buffer_field::SHARED_MEM_SCRATCH_ADDR as usize + 1,
        );
        add_vec4_constant_buffer(&mut props, 3, 1);
        add_u32_storage_buffer(&mut props, 0, BufferUsageFlags::WRITE);
        // 12288 words = 49152 B > Intel Iris Xe 32768 B SLM limit.
        let smem_id = props.add_shared_memory(MemoryDefinition::new(
            "shared_memory".to_owned(),
            AggregateType::ARRAY | AggregateType::U32,
            12288,
        ));

        let var_gid = alloc_const(&mut arena, IoVariable::GlobalId as i32);
        let c0 = alloc_const(&mut arena, 0);
        let ld_gid = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::Input,
            vec![var_gid, c0],
        );
        let gid = assign_local(&mut arena, &mut func, AggregateType::U32, ld_gid);

        let cb_srcs = [3, 0, 0].map(|v| alloc_const(&mut arena, v)).to_vec();
        let count = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::ConstantBuffer,
            cb_srcs,
        );
        let cmp_ret = alloc_op(
            &mut arena,
            Instruction::COMPARE_GREATER_OR_EQUAL_U32,
            StorageKind::None,
            vec![gid, count],
        );
        let if_ret = arena.alloc_block(AstBlockType::If, Some(cmp_ret));
        let ret = alloc_op(&mut arena, Instruction::RETURN, StorageKind::None, vec![]);
        arena.block_add(if_ret, ret);
        arena.block_add(func.main_block, if_ret);

        let sm_c = alloc_const(&mut arena, smem_id);
        let st_sm = alloc_op(
            &mut arena,
            Instruction::STORE,
            StorageKind::SharedMemory,
            vec![sm_c, gid, gid],
        );
        arena.block_add(func.main_block, st_sm);

        let bar = alloc_op(&mut arena, Instruction::BARRIER, StorageKind::None, vec![]);
        arena.block_add(func.main_block, bar);

        let cmp_0 = alloc_op(
            &mut arena,
            Instruction::COMPARE_EQUAL,
            StorageKind::None,
            vec![gid, c0],
        );
        let if_0 = arena.alloc_block(AstBlockType::If, Some(cmp_0));
        let ld_sm = alloc_op(
            &mut arena,
            Instruction::LOAD,
            StorageKind::SharedMemory,
            vec![sm_c, c0],
        );
        let store_ssbo = alloc_op(
            &mut arena,
            Instruction::STORE,
            StorageKind::StorageBuffer,
            vec![c0, c0, c0, ld_sm],
        );
        arena.block_add(if_0, store_ssbo);
        arena.block_add(func.main_block, if_0);

        info.functions.push(func);

        assert_eq!(
            crate::structured_ir::uniformity::demote_divergent_barriers(
                &mut info,
                &mut arena,
                &mut props,
                [64, 1, 1],
            ),
            crate::structured_ir::uniformity::BarrierDemotion::Rewritten
        );

        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 64, 1, 1);
        let usage = AttributeUsage::new();
        let host = HostCapabilities {
            supports_shader_barrier_divergence: false,
            supports_buffer_device_address: true,
            maximum_compute_shared_memory_size: 32768,
            ..HostCapabilities::default()
        };
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let ops = spirv_ops(&generate(&mut info, &arena, &params));

        assert!(
            capabilities(&ops)
                .contains(&(spirv::Capability::PhysicalStorageBufferAddresses as u32)),
            "48 KiB guest SMEM must spill to PhysicalStorageBuffer BDA on 32 KiB host"
        );
        let barrier_indices: Vec<usize> = ops
            .iter()
            .enumerate()
            .filter_map(|(i, (op, _))| (*op == spirv::Op::ControlBarrier as u32).then_some(i))
            .collect();
        assert_eq!(barrier_indices.len(), 1);
        let first_return_idx = ops
            .iter()
            .position(|(op, _)| *op == spirv::Op::Return as u32)
            .expect("OpReturn");
        assert!(first_return_idx > barrier_indices[0]);
        assert!(
            workgroup_variable_bytes(&ops) <= 4,
            "spilled Family 2 shader must use <= 4 B native Workgroup SLM"
        );
        assert_eq!(workgroup_variable_bytes(&ops), 0);
    }

    #[test]
    fn barrier_uniformization_family1_with_48kib_and_32kib_smem_keeps_wg_any_native_and_spills_guest()
     {
        for (smem_words, expected_stride) in [(12288, 49152u64), (8192, 32768u64)] {
            let (mut arena, mut info, mut props) = build_mkw_family1_ast(smem_words);
            assert_eq!(
                crate::structured_ir::uniformity::demote_divergent_barriers(
                    &mut info,
                    &mut arena,
                    &mut props,
                    [8, 8, 4],
                ),
                crate::structured_ir::uniformity::BarrierDemotion::Rewritten
            );

            let defs = ShaderDefinitions::compute(ShaderStage::Compute, 8, 8, 4);
            let usage = AttributeUsage::new();
            let host = HostCapabilities {
                supports_shader_barrier_divergence: false,
                supports_buffer_device_address: true,
                maximum_compute_shared_memory_size: 32768,
                ..HostCapabilities::default()
            };
            let params = CodeGenParameters {
                attribute_usage: &usage,
                definitions: &defs,
                properties: &props,
                host_capabilities: &host,
                target_api: TargetApi::Vulkan,
            };
            let ops = spirv_ops(&generate(&mut info, &arena, &params));

            // Guest SMEM spilled to BDA, while `ryu_wg_any` stays 4 B native Workgroup!
            assert!(
                capabilities(&ops)
                    .contains(&(spirv::Capability::PhysicalStorageBufferAddresses as u32)),
                "smem_words={smem_words} + 4B ryu_wg_any > 32768 must spill guest SMEM to BDA"
            );
            assert_eq!(
                workgroup_variable_bytes(&ops),
                4,
                "only 4 B native ryu_wg_any may remain in Workgroup storage"
            );
            // Verify stride constant matches byte-exact `(guest_bytes + 15) & !15`
            // (not polluted by the 4-byte native `ryu_wg_any`).
            let has_exact_stride = ops.iter().any(|(op, args)| {
                *op == spirv::Op::Constant as u32
                    && args.len() >= 4
                    && (u64::from(args[2]) | (u64::from(args[3]) << 32)) == expected_stride
            });
            assert!(
                has_exact_stride,
                "BDA shared-memory stride must remain byte-exact ({expected_stride})"
            );

            // All 5 barriers emitted and `OpAtomicOr` uses Workgroup scope on native `ryu_wg_any`.
            let barrier_count = ops
                .iter()
                .filter(|(op, _)| *op == spirv::Op::ControlBarrier as u32)
                .count();
            assert_eq!(barrier_count, 5);
            let const_u32 = |id: u32| -> u32 {
                ops.iter()
                    .find_map(|(op, args)| {
                        (*op == spirv::Op::Constant as u32 && args.len() >= 3 && args[1] == id)
                            .then(|| args[2])
                    })
                    .expect("constant operand")
            };
            let (_, atom_args) = ops
                .iter()
                .find(|(op, _)| *op == spirv::Op::AtomicOr as u32)
                .expect("OpAtomicOr");
            assert_eq!(const_u32(atom_args[3]), spirv::Scope::Workgroup as u32);
        }
    }

    #[test]
    fn spirv_codegen_is_byte_deterministic_across_hash_and_insertion_orders() {
        use crate::enums::{BufferUsageFlags, SamplerType, TextureFormat, TextureUsageFlags};
        use crate::structured_ir::definitions::{
            BufferDefinition, BufferLayout, MemoryDefinition, StructureField, StructureType,
            TextureDefinition,
        };

        let build_spirv = |reverse: bool| -> Vec<u8> {
            let mut arena = AstArena::new();
            let mut func = new_main(&mut arena);
            let mut info = StructuredProgramInfo::new();
            let mut props = ShaderProperties::new();

            // Allocate 4 non-SSA locals (each assigned twice so `declare_locals`
            // emits `OpVariable Function` for all 4) and insert into `func.locals`
            // in forward or reverse order.
            let mut local_ids = Vec::with_capacity(4);
            for i in 0..4 {
                let loc = arena.alloc_operand(OperandType::LocalVariable, i);
                arena.operand_mut(loc).var_type = AggregateType::U32;
                let c1 = alloc_const(&mut arena, i);
                let c2 = alloc_const(&mut arena, i + 10);
                let asg1 = arena.alloc_assignment(loc, c1);
                let asg2 = arena.alloc_assignment(loc, c2);
                arena.block_add(func.main_block, asg1);
                arena.block_add(func.main_block, asg2);
                local_ids.push(loc);
            }
            if reverse {
                for &loc in local_ids.iter().rev() {
                    func.locals.insert(loc);
                }
            } else {
                for &loc in &local_ids {
                    func.locals.insert(loc);
                }
            }
            info.functions.push(func);

            // Local memories (HashMap<i32, MemoryDefinition>).
            for i in 0..3 {
                props.add_local_memory(MemoryDefinition::new(
                    format!("lmem_{i}"),
                    AggregateType::ARRAY | AggregateType::U32,
                    16 + i * 4,
                ));
            }

            // Constant & storage buffers inserted in forward or reverse order.
            let mut cbs = [1, 3, 5, 7];
            let mut sbs = [0, 2, 4, 6];
            if reverse {
                cbs.reverse();
                sbs.reverse();
            }
            for binding in cbs {
                props.add_or_update_constant_buffer(BufferDefinition::new(
                    BufferLayout::Std140,
                    0,
                    binding,
                    format!("cb_{binding}"),
                    StructureType::new(vec![StructureField::new(
                        AggregateType::ARRAY | AggregateType::VECTOR4 | AggregateType::FP32,
                        "data".to_owned(),
                        4,
                    )]),
                ));
            }
            for binding in sbs {
                props.add_or_update_storage_buffer(
                    BufferDefinition::new(
                        BufferLayout::Std430,
                        1,
                        binding,
                        format!("sb_{binding}"),
                        StructureType::new(vec![StructureField::new(
                            AggregateType::ARRAY | AggregateType::U32,
                            "data".to_owned(),
                            0,
                        )]),
                    )
                    .with_flags(BufferUsageFlags::WRITE),
                );
            }

            // Textures & images inserted in forward or reverse order.
            let mut bindings = [0, 1, 2, 3];
            if reverse {
                bindings.reverse();
            }
            for binding in bindings {
                props.add_or_update_texture(TextureDefinition::simple(
                    2,
                    binding,
                    format!("tex_{binding}"),
                    SamplerType::TEXTURE_2D,
                ));
                props.add_or_update_image(TextureDefinition::new(
                    3,
                    binding,
                    1,
                    false,
                    format!("img_{binding}"),
                    SamplerType::TEXTURE_2D,
                    TextureFormat::R32Uint,
                    TextureUsageFlags::IMAGE_STORE,
                ));
            }

            // Inputs & outputs inserted in forward or reverse order.
            let mut io_defs = [
                IoDefinition::new(StorageKind::Input, IoVariable::UserDefined, 0, 0),
                IoDefinition::new(StorageKind::Input, IoVariable::UserDefined, 1, 0),
                IoDefinition::new(StorageKind::Input, IoVariable::UserDefined, 2, 0),
                IoDefinition::simple(StorageKind::Input, IoVariable::FragmentCoord),
                IoDefinition::new(StorageKind::Output, IoVariable::FragmentOutputColor, 0, 0),
                IoDefinition::new(StorageKind::Output, IoVariable::FragmentOutputColor, 1, 0),
                IoDefinition::new(StorageKind::Output, IoVariable::FragmentOutputColor, 2, 0),
            ];
            if reverse {
                io_defs.reverse();
            }
            for io_def in io_defs {
                info.io_definitions.insert(io_def);
            }

            let defs = graphics_defs(ShaderStage::Fragment);
            let usage = AttributeUsage::new();
            let host = HostCapabilities::default();
            let params = CodeGenParameters {
                attribute_usage: &usage,
                definitions: &defs,
                properties: &props,
                host_capabilities: &host,
                target_api: TargetApi::Vulkan,
            };
            let bytes = generate(&mut info, &arena, &params);
            validate_spirv(&bytes);
            bytes
        };

        let baseline = build_spirv(false);
        for run in 0..8 {
            let reverse = (run & 1) != 0;
            let bytes = build_spirv(reverse);
            assert_eq!(
                bytes, baseline,
                "SPIR-V output must be byte-identical across runs (run={run}, reverse={reverse})",
            );
        }
    }

    #[test]
    fn generate_block_stops_emitting_after_terminator_in_same_block() {
        let assert_single_block_terminators = |bytes: &[u8]| {
            validate_spirv(bytes);
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut in_block = false;
            let mut terminated = false;
            let mut i = 5;
            while i < words.len() {
                let len = (words[i] >> 16) as usize;
                let op = words[i] & 0xFFFF;
                if op == spirv::Op::Label as u32 {
                    if in_block {
                        assert!(
                            terminated,
                            "previous SPIR-V block lacked a terminator before OpLabel"
                        );
                    }
                    in_block = true;
                    terminated = false;
                } else if op == spirv::Op::FunctionEnd as u32 {
                    if in_block {
                        assert!(
                            terminated,
                            "final SPIR-V block lacked a terminator before OpFunctionEnd"
                        );
                    }
                    in_block = false;
                    terminated = false;
                } else if in_block {
                    assert!(
                        !terminated,
                        "SPIR-V instruction (op={op}) emitted after block terminator"
                    );
                    if [
                        spirv::Op::Branch as u32,
                        spirv::Op::BranchConditional as u32,
                        spirv::Op::Return as u32,
                        spirv::Op::ReturnValue as u32,
                        spirv::Op::Kill as u32,
                        spirv::Op::Unreachable as u32,
                    ]
                    .contains(&op)
                    {
                        terminated = true;
                    }
                }
                i += len;
            }
        };

        // Case 1: While loops containing LOOP_CONTINUE (inside an If) and
        // LOOP_BREAK followed by dead arithmetic, plus main containing RETURN
        // followed by dead arithmetic.
        let mut arena = AstArena::new();
        let mut func = new_main(&mut arena);
        let cond = arena.alloc_operand(OperandType::Constant, 1);
        arena.operand_mut(cond).var_type = AggregateType::BOOL;
        let while_block = arena.alloc_block(AstBlockType::While, Some(cond));

        let if_cond = arena.alloc_operand(OperandType::Constant, 0);
        arena.operand_mut(if_cond).var_type = AggregateType::BOOL;
        let if_block = arena.alloc_block(AstBlockType::If, Some(if_cond));
        let cont_op = alloc_op(
            &mut arena,
            Instruction::LOOP_CONTINUE,
            StorageKind::None,
            vec![],
        );
        arena.block_add(if_block, cont_op);
        let dead_after_cont = alloc_const(&mut arena, 99);
        let dead_loc = arena.alloc_operand(OperandType::LocalVariable, 1);
        arena.operand_mut(dead_loc).var_type = AggregateType::S32;
        func.locals.insert(dead_loc);
        let dead_cont_asg = arena.alloc_assignment(dead_loc, dead_after_cont);
        arena.block_add(if_block, dead_cont_asg);
        arena.block_add(while_block, if_block);

        let break_op = alloc_op(
            &mut arena,
            Instruction::LOOP_BREAK,
            StorageKind::None,
            vec![],
        );
        arena.block_add(while_block, break_op);

        // Trailing dead assignment after LOOP_BREAK inside the While block.
        let dead_a = alloc_const(&mut arena, 11);
        let dead_b = alloc_const(&mut arena, 22);
        let dead_add = alloc_op(
            &mut arena,
            Instruction::ADD,
            StorageKind::None,
            vec![dead_a, dead_b],
        );
        let dead_asg = arena.alloc_assignment(dead_loc, dead_add);
        arena.block_add(while_block, dead_asg);

        arena.block_add(func.main_block, while_block);

        // Trailing RETURN followed by another dead assignment in main_block.
        let ret_op = alloc_op(&mut arena, Instruction::RETURN, StorageKind::None, vec![]);
        arena.block_add(func.main_block, ret_op);
        let dead_c = alloc_const(&mut arena, 33);
        let dead_asg2 = arena.alloc_assignment(dead_loc, dead_c);
        arena.block_add(func.main_block, dead_asg2);

        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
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
        assert_single_block_terminators(&bytes);
    }

    #[test]
    fn gp_passthrough_geometry_emits_valid_invocations_and_output_topology() {
        use crate::enums::InputTopology;
        use crate::gpu_accessor::GpuAccessor;
        use crate::translation::shader_header::ShaderHeader;

        struct RawHeaderAccessor {
            words: Vec<u64>,
        }

        impl GpuAccessor for RawHeaderAccessor {
            fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
                &self.words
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

        // Construct a Maxwell/Ampere Geometry passthrough SPH where cw2[24..32]
        // (threads_per_input_primitive) == 0 and cw3[24..28] (output_topology) == 0.
        let cw0: u32 = (4u32 << 10) | (1u32 << 24); // stage=Geometry (4), gp_passthrough=1
        let cw1: u32 = 0;
        let cw2: u32 = 0; // threads_per_input_primitive = 0
        let cw3: u32 = 0; // output_topology = 0 -> parsed as PointList
        let mut header_qwords = vec![0u64; 10];
        header_qwords[0] = u64::from(cw0) | (u64::from(cw1) << 32);
        header_qwords[1] = u64::from(cw2) | (u64::from(cw3) << 32);

        let accessor = RawHeaderAccessor {
            words: header_qwords,
        };
        let header = ShaderHeader::new(&accessor, 0);
        assert_eq!(header.stage, ShaderStage::Geometry);
        assert!(header.gp_passthrough);
        assert_eq!(header.threads_per_input_primitive, 0);
        assert_eq!(header.output_topology, OutputTopology::PointList);

        let gs = crate::program::GpuGraphicsState {
            topology: InputTopology::Triangles,
            ..crate::program::GpuGraphicsState::default()
        };
        let defs = ShaderDefinitions::graphics(
            header.stage,
            gs,
            header.stage == ShaderStage::Geometry && header.gp_passthrough,
            header.threads_per_input_primitive as i32,
            header.output_topology,
            header.max_output_vertex_count as i32,
        );

        let collect_exec_modes = |defs: &ShaderDefinitions| -> Vec<(u32, Vec<u32>)> {
            let bytes = gen_spirv(defs);
            validate_spirv(&bytes);
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut modes = Vec::new();
            let mut i = 5;
            while i < words.len() {
                let len = (words[i] >> 16) as usize;
                let op = words[i] & 0xFFFF;
                if op == spirv::Op::ExecutionMode as u32 && len >= 3 {
                    modes.push((words[i + 2], words[i + 3..i + len].to_vec()));
                }
                i += len;
            }
            modes
        };

        let modes = collect_exec_modes(&defs);
        assert!(
            modes.contains(&(spirv::ExecutionMode::Triangles as u32, vec![])),
            "expected InputTriangles execution mode, got {modes:?}"
        );
        assert!(
            modes.contains(&(spirv::ExecutionMode::Invocations as u32, vec![1])),
            "gp_passthrough with cw2 invocations=0 must emit Invocations 1, got {modes:?}"
        );
        assert!(
            modes.contains(&(spirv::ExecutionMode::OutputTriangleStrip as u32, vec![])),
            "gp_passthrough with Triangles input must emit OutputTriangleStrip, got {modes:?}"
        );
        assert!(
            !modes
                .iter()
                .any(|(m, _)| *m == spirv::ExecutionMode::OutputPoints as u32),
            "gp_passthrough with Triangles input must not emit OutputPoints, got {modes:?}"
        );
        assert!(
            modes.contains(&(spirv::ExecutionMode::OutputVertices as u32, vec![3])),
            "gp_passthrough with Triangles input must emit OutputVertices 3, got {modes:?}"
        );

        // Defensive codegen clamp: even if `threads_per_input_primitive` is mutated to 0,
        // `add_execution_modes` must still never emit `Invocations 0`.
        let mut zero_inv_defs = defs;
        zero_inv_defs.threads_per_input_primitive = 0;
        let zero_modes = collect_exec_modes(&zero_inv_defs);
        assert!(
            zero_modes.contains(&(spirv::ExecutionMode::Invocations as u32, vec![1])),
            "generator must clamp Invocations to >= 1, got {zero_modes:?}"
        );
    }

    /// Creates a shader that accesses global memory through the given helpers. Returns the
    /// arena, the program and the constant low half of the addresses.
    fn new_bda_program(helpers: &[&str]) -> (AstArena, StructuredProgramInfo) {
        let mut arena = AstArena::new();
        let mut info = StructuredProgramInfo::new();
        info.functions.push(new_main(&mut arena));
        for name in helpers {
            let args_count = match *name {
                "BdaGlobalAtomicAdd" | "BdaGlobalStore32" => 3,
                _ => 2,
            };
            info.functions.push(
                crate::structured_ir::structured_function::StructuredFunction::new(
                    arena.alloc_block(AstBlockType::Main, None),
                    (*name).to_string(),
                    AggregateType::S32,
                    vec![AggregateType::S32; args_count],
                    vec![],
                ),
            );
        }
        (arena, info)
    }

    /// Calls the helper `function` with `address` and the value 1, if it takes one.
    fn alloc_bda_call(
        arena: &mut AstArena,
        info: &StructuredProgramInfo,
        function: usize,
        address: i32,
    ) -> NodeId {
        let mut sources = vec![function as i32, address, 0];
        sources.resize(1 + info.functions[function].in_arguments.len(), 1);
        let sources = sources.into_iter().map(|v| alloc_const(arena, v)).collect();
        alloc_op(arena, Instruction::CALL, StorageKind::None, sources)
    }

    /// Generates the shader, and returns whether the accesses to guest memory by `inst`
    /// are `Coherent`, in order of first use and without duplicates.
    fn bda_access_coherency(
        arena: &AstArena,
        info: &mut StructuredProgramInfo,
        inst: spirv::Op,
    ) -> Vec<bool> {
        let mut props = ShaderProperties::new();
        add_u32_storage_buffer(&mut props, 0, crate::enums::BufferUsageFlags::WRITE);
        add_vec4_constant_buffer(
            &mut props,
            crate::constants::SUPPORT_BUFFER_BINDING as i32,
            crate::constants::support_buffer_field::BDA_PAGE_TABLE_ADDR as usize + 1,
        );
        let host = HostCapabilities {
            supports_buffer_device_address: true,
            ..HostCapabilities::default()
        };
        let ops = gen_compute(info, arena, &props, &host);
        let find = |inst: spirv::Op, index: usize, id: u32| {
            let op = ops
                .iter()
                .find(|(op, args)| *op == inst as u32 && args[index] == id);
            op.map(|(_, args)| args)
        };
        let u32_ty = ops
            .iter()
            .find(|(op, args)| *op == spirv::Op::TypeInt as u32 && args[1..] == [32, 0])
            .expect("u32 type")
            .1[0];
        let pointer_index = usize::from(inst != spirv::Op::Store) * 2;
        let mut coherency = Vec::new();
        for (_, args) in ops.iter().filter(|(op, _)| *op == inst as u32) {
            // Page table entries are not words, and other memory has no address.
            let pointer = find(spirv::Op::AccessChain, 1, args[pointer_index]);
            let Some(block) = pointer.and_then(|ptr| find(spirv::Op::ConvertUToPtr, 1, ptr[2]))
            else {
                continue;
            };
            let block_ty = find(spirv::Op::TypePointer, 0, block[0]).expect("pointer type")[2];
            let members = find(spirv::Op::TypeStruct, 0, block_ty).expect("struct type");
            if members[1] != u32_ty {
                continue;
            }
            let decorations = ops
                .iter()
                .filter(|(op, args)| *op == spirv::Op::MemberDecorate as u32 && args[0] == block_ty)
                .map(|(_, args)| args[2]);
            let decorations: Vec<u32> = decorations.collect();
            let count = |decoration| decorations.iter().filter(|&&d| d == decoration).count();
            assert_eq!(count(spirv::Decoration::Offset as u32), 1);
            coherency.push(count(spirv::Decoration::Coherent as u32) == 1);
        }
        coherency
    }

    #[test]
    fn read_only_bda_is_only_coherent_with_device_scope_barriers() {
        for (barrier, name, is_coherent) in [
            (None, "BdaGlobalLoad32", false),
            (
                Some(Instruction::GROUP_MEMORY_BARRIER),
                "BdaGlobalLoad32",
                false,
            ),
            (Some(Instruction::MEMORY_BARRIER), "BdaGlobalLoad32", true),
            (
                Some(Instruction::MEMORY_BARRIER),
                "BdaGlobalConstLoad32",
                false,
            ),
        ] {
            let (mut arena, mut info) = new_bda_program(&[name]);
            let load = alloc_bda_call(&mut arena, &info, 1, 0x1000);
            assign_local(&mut arena, &mut info.functions[0], AggregateType::S32, load);
            if let Some(inst) = barrier {
                let barrier = alloc_op(&mut arena, inst, StorageKind::None, vec![]);
                arena.block_add(info.functions[0].main_block, barrier);
            }
            let coherency = bda_access_coherency(&arena, &mut info, spirv::Op::Load);
            assert_eq!(coherency, [is_coherent], "{barrier:?} {name}");
        }
    }

    #[test]
    fn bda_atomics_do_not_make_other_loads_coherent() {
        let (mut arena, mut info) =
            new_bda_program(&["BdaGlobalAtomicAdd", "BdaGlobalLoad32", "BdaGlobalStore32"]);
        for function in [1, 2] {
            let call = alloc_bda_call(&mut arena, &info, function, 0x1000);
            assign_local(&mut arena, &mut info.functions[0], AggregateType::S32, call);
        }
        info.functions[3].return_type = AggregateType::VOID;
        let store = alloc_bda_call(&mut arena, &info, 3, 0x1000);
        arena.block_add(info.functions[0].main_block, store);

        for (inst, is_coherent) in [
            (spirv::Op::AtomicIAdd, true),
            (spirv::Op::Load, false),
            (spirv::Op::Store, true),
        ] {
            let coherency = bda_access_coherency(&arena, &mut info, inst);
            assert_eq!(coherency, [is_coherent], "{inst:?}");
        }
    }

    #[test]
    fn atomics_on_other_memory_do_not_make_bda_coherent() {
        // The only difference between the two is that buffers can alias global memory.
        for (storage_kind, is_coherent) in [
            (StorageKind::SharedMemory, false),
            (StorageKind::StorageBuffer, true),
        ] {
            let (mut arena, info) = new_bda_program(&["BdaGlobalStore32"]);
            let sources = [0, 0, 0, 1].map(|v| alloc_const(&mut arena, v)).to_vec();
            let atomic = alloc_op(&mut arena, Instruction::ATOMIC_ADD, storage_kind, sources);
            arena.block_add(info.functions[0].main_block, atomic);
            let store = alloc_bda_call(&mut arena, &info, 1, 0x1000);
            arena.block_add(info.functions[0].main_block, store);
            let coherency = BdaCoherency::new(&info, &arena);
            let kind = BdaGlobalKind::Store32;
            assert_eq!(
                coherency.is_coherent(kind, "BdaGlobalStore32", store),
                is_coherent
            );
        }
    }

    #[test]
    fn loads_that_a_loop_waits_for_are_coherent() {
        /// How the loop ends.
        #[derive(Debug, Clone, Copy, PartialEq)]
        enum Exit {
            Condition,
            Break,
            Continue,
            Counter,
        }

        for has_atomic in [true, false] {
            for exit in [Exit::Condition, Exit::Break, Exit::Continue, Exit::Counter] {
                let helpers = ["BdaGlobalLoad32", "BdaGlobalLoadU8", "BdaGlobalAtomicAdd"];
                let helpers = &helpers[..2 + usize::from(has_atomic)];
                let (mut arena, mut info) = new_bda_program(helpers);
                let main_block = info.functions[0].main_block;
                if has_atomic {
                    let atomic = alloc_bda_call(&mut arena, &info, 3, 0x2000);
                    arena.block_add(main_block, atomic);
                }

                // do { flag = load(..); data = loadU8(..); i = i + 1; } while (..);
                let loop_block = arena.alloc_block(AstBlockType::DoWhile, None);
                arena.block_add(main_block, loop_block);
                let counter = arena.alloc_local(AggregateType::S32);
                info.functions[0].locals.insert(counter);
                let mut assign = |arena: &mut AstArena, dest, source| {
                    let assignment = arena.alloc_assignment(dest, source);
                    arena.block_add(loop_block, assignment);
                    info.functions[0].locals.insert(dest);
                };
                let flag = arena.alloc_local(AggregateType::S32);
                let data = arena.alloc_local(AggregateType::S32);
                let sources = |values: [i32; 3], arena: &mut AstArena| -> Vec<NodeId> {
                    values.map(|value| alloc_const(arena, value)).to_vec()
                };
                let load_flag = sources([1, 0x1000, 0], &mut arena);
                let load_data = sources([2, 0x1004, 0], &mut arena);
                let call = Instruction::CALL;
                let load_flag = alloc_op(&mut arena, call, StorageKind::None, load_flag);
                let load_data = alloc_op(&mut arena, call, StorageKind::None, load_data);
                assign(&mut arena, flag, load_flag);
                assign(&mut arena, data, load_data);
                let one = alloc_const(&mut arena, 1);
                let next = vec![counter, one];
                let next = alloc_op(&mut arena, Instruction::ADD, StorageKind::None, next);
                assign(&mut arena, counter, next);

                let value = if exit == Exit::Counter { counter } else { flag };
                let limit = alloc_const(&mut arena, 0);
                let compare = Instruction::COMPARE_EQUAL;
                let mut condition =
                    alloc_op(&mut arena, compare, StorageKind::None, vec![value, limit]);
                if exit == Exit::Break {
                    let if_block = arena.alloc_block(AstBlockType::If, Some(condition));
                    arena.block_add(loop_block, if_block);
                    let inst = Instruction::LOOP_BREAK;
                    let loop_break = alloc_op(&mut arena, inst, StorageKind::None, vec![]);
                    arena.block_add(if_block, loop_break);
                    condition = alloc_const(&mut arena, 1);
                } else if exit == Exit::Continue {
                    // `while (true) { flag = load(..); if (flag == 0) continue; break; }`
                    let if_block = arena.alloc_block(AstBlockType::If, Some(condition));
                    arena.block_add(loop_block, if_block);
                    let loop_continue = alloc_op(
                        &mut arena,
                        Instruction::LOOP_CONTINUE,
                        StorageKind::None,
                        vec![],
                    );
                    arena.block_add(if_block, loop_continue);
                    let loop_break = alloc_op(
                        &mut arena,
                        Instruction::LOOP_BREAK,
                        StorageKind::None,
                        vec![],
                    );
                    arena.block_add(loop_block, loop_break);
                    condition = alloc_const(&mut arena, 1);
                }
                arena.set_block_condition(loop_block, Some(condition));

                let coherency = BdaCoherency::new(&info, &arena);
                let is_flag_coherent =
                    coherency.is_coherent(BdaGlobalKind::Load32, "BdaGlobalLoad32", load_flag);
                assert_eq!(
                    is_flag_coherent,
                    has_atomic && exit != Exit::Counter,
                    "{exit:?}"
                );
                assert!(!coherency.is_coherent(
                    BdaGlobalKind::LoadU8,
                    "BdaGlobalLoadU8",
                    load_data
                ));
                if !matches!(exit, Exit::Break | Exit::Continue) {
                    let coherency = bda_access_coherency(&arena, &mut info, spirv::Op::Load);
                    assert_eq!(coherency, [is_flag_coherent, false], "{exit:?}");
                }
            }
        }
    }

    #[test]
    fn loads_of_functions_called_by_a_waiting_loop_are_coherent() {
        let (mut arena, mut info) = new_bda_program(&["BdaGlobalLoad32", "BdaGlobalAtomicAdd"]);
        let mut multi_target = new_main(&mut arena);
        multi_target.name = "MultiTarget".to_string();
        let load = alloc_bda_call(&mut arena, &info, 1, 0x1000);
        assign_local(&mut arena, &mut multi_target, AggregateType::S32, load);
        info.functions.push(multi_target);

        let callee = alloc_const(&mut arena, 3);
        let call = alloc_op(
            &mut arena,
            Instruction::CALL,
            StorageKind::None,
            vec![callee],
        );
        let loop_block = arena.alloc_block(AstBlockType::DoWhile, Some(call));
        arena.block_add(info.functions[0].main_block, loop_block);
        let coherency = BdaCoherency::new(&info, &arena);
        assert!(coherency.is_coherent(BdaGlobalKind::Load32, "BdaGlobalLoad32", load));
    }

    #[test]
    fn readonly_ssbos_are_only_restrict_if_no_ssbo_is_written() {
        use crate::enums::BufferUsageFlags;

        for other_flags in [BufferUsageFlags::NONE, BufferUsageFlags::WRITE] {
            let mut arena = AstArena::new();
            let mut info = StructuredProgramInfo::new();
            info.functions.push(new_main(&mut arena));
            let mut props = ShaderProperties::new();
            add_u32_storage_buffer(&mut props, 0, BufferUsageFlags::NONE);
            add_u32_storage_buffer(&mut props, 1, other_flags);

            let ops = gen_compute(&mut info, &arena, &props, &HostCapabilities::default());
            let is_written = other_flags == BufferUsageFlags::WRITE;
            for (name, non_writable) in [("sb0", true), ("sb1", !is_written)] {
                let id = var_id_by_name(&ops, name);
                let has = |decoration| has_decoration(&ops, id, decoration);
                assert_eq!(has(spirv::Decoration::NonWritable), non_writable);
                assert_eq!(has(spirv::Decoration::Restrict), !is_written);
            }
        }
    }

    #[test]
    fn fragment_inputs_declare_the_capability_of_their_built_in() {
        for (io_variable, capability) in [
            (IoVariable::Layer, spirv::Capability::Geometry),
            (IoVariable::ViewportIndex, spirv::Capability::MultiViewport),
            (IoVariable::ClipDistance, spirv::Capability::ClipDistance),
        ] {
            let mut arena = AstArena::new();
            let mut func = new_main(&mut arena);
            let mut sources = vec![alloc_const(&mut arena, io_variable as i32)];
            let var_type = if io_variable == IoVariable::ClipDistance {
                sources.push(alloc_const(&mut arena, 1));
                AggregateType::FP32
            } else {
                AggregateType::S32
            };
            let load = alloc_op(&mut arena, Instruction::LOAD, StorageKind::Input, sources);
            assign_local(&mut arena, &mut func, var_type, load);
            let mut info = StructuredProgramInfo::new();
            info.functions.push(func);
            info.io_definitions
                .insert(IoDefinition::simple(StorageKind::Input, io_variable));

            let caps = capabilities(&gen_fragment(&mut info, &arena, false));
            for other in [
                spirv::Capability::Geometry,
                spirv::Capability::MultiViewport,
                spirv::Capability::ClipDistance,
            ] {
                assert_eq!(caps.contains(&(other as u32)), other == capability);
            }
        }
    }

    #[test]
    fn sample_masks_are_loaded_from_an_array() {
        let mut arena = AstArena::new();
        let mut func = new_main(&mut arena);
        let sources = vec![
            alloc_const(&mut arena, IoVariable::SampleMask as i32),
            alloc_const(&mut arena, 0),
        ];
        let load = alloc_op(&mut arena, Instruction::LOAD, StorageKind::Input, sources);
        assign_local(&mut arena, &mut func, AggregateType::S32, load);
        let mut info = StructuredProgramInfo::new();
        info.functions.push(func);
        info.io_definitions.insert(IoDefinition::simple(
            StorageKind::Input,
            IoVariable::SampleMask,
        ));

        let ops = gen_fragment(&mut info, &arena, false);
        let find = |op: spirv::Op, matches: &dyn Fn(&[u32]) -> bool| {
            let mut found = ops
                .iter()
                .filter(|(o, args)| *o == op as u32 && matches(args));
            found
                .next()
                .map(|(_, args)| args.clone())
                .expect("instruction")
        };
        let variable = find(spirv::Op::Decorate, &|args| {
            args[1..]
                == [
                    spirv::Decoration::BuiltIn as u32,
                    spirv::BuiltIn::SampleMask as u32,
                ]
        })[0];
        let pointer_type = find(spirv::Op::Variable, &|args| args[1] == variable)[0];
        let array_type = find(spirv::Op::TypePointer, &|args| args[0] == pointer_type)[2];
        find(spirv::Op::TypeArray, &|args| args[0] == array_type);
        let element = find(spirv::Op::AccessChain, &|args| args[2] == variable)[1];
        find(spirv::Op::Load, &|args| args[2] == element);
    }
}
