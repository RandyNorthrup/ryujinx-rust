// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Translation context: orchestrates the full shader translation pipeline.
//!
//! Owns a decoded program and drives CFG construction, SSA conversion,
//! optimization passes, and code generation (GLSL / SPIR-V).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_const_for_fn,
    clippy::too_many_lines
)]

use std::sync::Arc;

use ryujinx_common::hash::Hash128;

use crate::enums::ShaderStage;
use crate::gpu_accessor::GpuAccessor;
use crate::ir::IrFunction;
use crate::program::{ShaderProgram, ShaderProgramInfo};
use crate::structured_ir::structured_program;
use crate::structured_ir::uniformity::{BarrierDemotion, demote_divergent_barriers};
use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::control_flow_graph::ControlFlowGraph;
use crate::translation::dominance;
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::helper_function_manager::HelperFunctionManager;
use crate::translation::host_capabilities::HostCapabilities;
use crate::translation::io_usage::IoUsage;
use crate::translation::mesh_emulation::{
    AmpereMeshStageKind, AmpereStageMemoryLayout, MeshRecordLayout, MeshWorkgroupOutput,
};
use crate::translation::optimizations::global_to_storage::has_global_memory_writes;
use crate::translation::optimizations::optimizer;
use crate::translation::register_usage;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::resource_reservations::ResourceReservations;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::ssa;
use crate::translation::target::{TargetLanguage, TranslationFlags};
use crate::translation::transform_context::TransformContext;
use crate::translation::transform_passes;
use crate::translation::translation_options::TranslationOptions;

use crate::codegen::CodeGenParameters;
use crate::codegen::glsl;
use crate::codegen::spirv;

use crate::decoders::decoded_program::DecodedProgram;

use super::translator::{self, FunctionCode};

/// Shader translation context.
///
/// Owns the decoded program and pipeline configuration. Call [`translate`] to
/// produce a compiled [`ShaderProgram`].
///
/// [`translate`]: TranslatorContext::translate
pub struct TranslatorContext {
    program: DecodedProgram,
    local_memory_size: i32,
    vertex_output: IoUsage,

    address: u64,
    size: i32,

    definitions: ShaderDefinitions,
    gpu_accessor: Arc<dyn GpuAccessor>,
    options: TranslationOptions,

    /// Whether a layer output was written.
    pub layer_output_written: bool,
    /// Layer output attribute offset.
    pub layer_output_attribute: i32,
}

impl TranslatorContext {
    /// Creates a new translation context.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        address: u64,
        size: i32,
        local_memory_size: i32,
        definitions: ShaderDefinitions,
        gpu_accessor: Box<dyn GpuAccessor>,
        options: TranslationOptions,
        program: DecodedProgram,
    ) -> Self {
        Self {
            program,
            local_memory_size,
            vertex_output: IoUsage::new(FeatureFlags::NONE, 0, -1),
            address,
            size,
            definitions,
            gpu_accessor: Arc::from(gpu_accessor),
            options,
            layer_output_written: false,
            layer_output_attribute: 0,
        }
    }

    // -- Accessors --------------------------------------------------------

    /// Shader binary address.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// Binary size in bytes.
    #[must_use]
    pub const fn size(&self) -> i32 {
        self.size
    }

    /// Constant buffer 1 data size.
    #[must_use]
    pub const fn cb1_data_size(&self) -> i32 {
        self.program.cb1_data_size
    }

    /// Attribute usage from the decoded program.
    #[must_use]
    pub fn attribute_usage(&self) -> &AttributeUsage {
        &self.program.attribute_usage
    }

    /// Pipeline definitions.
    #[must_use]
    pub fn definitions(&self) -> &ShaderDefinitions {
        &self.definitions
    }

    /// Mutable pipeline definitions.
    pub fn definitions_mut(&mut self) -> &mut ShaderDefinitions {
        &mut self.definitions
    }

    /// Shader stage.
    #[must_use]
    pub fn stage(&self) -> ShaderStage {
        self.definitions.stage
    }

    /// GPU accessor trait object.
    #[must_use]
    pub fn gpu_accessor(&self) -> &dyn GpuAccessor {
        self.gpu_accessor.as_ref()
    }

    /// Translation options.
    #[must_use]
    pub const fn options(&self) -> &TranslationOptions {
        &self.options
    }

    /// Mutable reference to the decoded program.
    pub fn program_mut(&mut self) -> &mut DecodedProgram {
        &mut self.program
    }

    /// Re-parses the 80-byte Shader Program Header at `self.address`.
    #[must_use]
    pub fn read_header(&self) -> crate::translation::shader_header::ShaderHeader {
        crate::translation::shader_header::ShaderHeader::new(
            self.gpu_accessor.as_ref(),
            self.address,
        )
    }

    /// Returns `true` if any decoded Ampere instruction accesses guest shared
    /// memory directly via `LDS`/`STS`/`ATOMS` (as opposed to `ISBERD`/`ISBEWR`).
    #[must_use]
    pub fn uses_ampere_lds_sts(&self) -> bool {
        for func in self.program.functions() {
            if let Some(ref blocks) = func.blocks {
                for blk in blocks {
                    for op in &blk.op_codes {
                        let opc = (op.raw_op_code & 0xfff) as u16;
                        if matches!(opc, 0x984 | 0x388 | 0x988 | 0x38c | 0x38d | 0xf8c) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Whether transform feedback is emulated (host lacks native TFB).
    #[must_use]
    fn is_transform_feedback_emulated(&self) -> bool {
        !self.gpu_accessor.query_host_supports_transform_feedback()
            && self.gpu_accessor.query_transform_feedback_enabled()
    }

    /// Whether the shader has any store operations (or TFB requires stores).
    #[must_use]
    pub fn has_store(&self) -> bool {
        self.program.used_features.contains(FeatureFlags::STORE)
            || (self.is_transform_feedback_emulated() && self.definitions.last_in_vertex_pipeline)
    }

    // -- Depth register ---------------------------------------------------

    /// Register index at which the depth output lives (`4 * active_rts + 1`,
    /// immediately past the 4-register color blocks and the sample-mask slot).
    #[must_use]
    pub fn get_depth_register(&self) -> i32 {
        depth_output_register(self.definitions.omap_targets)
    }

    // -- Layer output -----------------------------------------------------

    /// Records that the layer output attribute was written.
    pub fn set_layer_output_attribute(&mut self, attr: i32) {
        self.layer_output_written = true;
        self.layer_output_attribute = attr;
    }

    /// Marks this context as the last stage before fragment.
    pub fn set_last_in_vertex_pipeline(&mut self) {
        self.definitions.last_in_vertex_pipeline = true;
    }

    /// Merges attribute usage from the next pipeline stage.
    pub fn set_next_stage(&mut self, next: &Self) {
        let mut next_usage = next.program.attribute_usage.clone();
        self.program.attribute_usage.merge_from_next_stage(
            self.definitions.gp_passthrough,
            next.program
                .used_features
                .contains(FeatureFlags::FIXED_FUNC_ATTR),
            &mut next_usage,
        );

        if next.definitions.stage != ShaderStage::Fragment
            && (next.definitions.stage != ShaderStage::Geometry || !next.definitions.gp_passthrough)
        {
            self.definitions.last_in_vertex_pipeline = false;
        }
    }

    // -- Translate (single shader) ----------------------------------------

    /// Translates this shader into a compiled program.
    pub fn translate(&mut self, as_compute: bool) -> ShaderProgram {
        let mut resource_manager = self.create_resource_manager(as_compute);

        let uses_local = self
            .program
            .used_features
            .contains(FeatureFlags::LOCAL_MEMORY);
        resource_manager.set_current_local_memory(self.local_memory_size, uses_local);

        if self.stage() == ShaderStage::Compute {
            let uses_shared = self
                .program
                .used_features
                .contains(FeatureFlags::SHARED_MEMORY);
            let shared_size = self.gpu_accessor.query_compute_shared_memory_size();
            resource_manager.set_current_shared_memory(shared_size, uses_shared);
        }

        let attr_usage = self.program.attribute_usage.clone();
        let params = translator::EmitShaderParams {
            definitions: &self.definitions,
            attribute_usage: &attr_usage,
            gpu_accessor: Arc::clone(&self.gpu_accessor),
            stage: self.definitions.stage,
            options: &self.options,
            clip_distances_written: self.program.clip_distances_written,
        };
        let (code, _init_ops, mut resource_manager) = translator::emit_shader(
            &params,
            resource_manager,
            &mut self.program,
            as_compute,
            true,
        );

        if resource_manager.gp_passthrough_emulated_viewport_mask {
            let user_vecs = (self.program.attribute_usage.passthrough_attributes
                | self.program.attribute_usage.used_output_attributes)
                .count_ones();
            self.definitions
                .expand_gp_passthrough_viewport_mask_vertices(user_vecs);
        }

        self.translate_inner(
            code,
            &mut resource_manager,
            self.program.used_features,
            self.program.clip_distances_written,
            as_compute,
        )
    }

    /// Translates two shaders (dual-vertex) into a single program.
    pub fn translate_dual(&mut self, other: &mut Self, as_compute: bool) -> ShaderProgram {
        let mut resource_manager = self.create_resource_manager(as_compute);

        let uses_local = self
            .program
            .used_features
            .contains(FeatureFlags::LOCAL_MEMORY);
        resource_manager.set_current_local_memory(self.local_memory_size, uses_local);

        let attr_usage = self.program.attribute_usage.clone();
        let merged_clip =
            self.program.clip_distances_written | other.program.clip_distances_written;
        let params = translator::EmitShaderParams {
            definitions: &self.definitions,
            attribute_usage: &attr_usage,
            gpu_accessor: Arc::clone(&self.gpu_accessor),
            stage: self.definitions.stage,
            options: &self.options,
            clip_distances_written: merged_clip,
        };
        let (code, _, mut resource_manager) = translator::emit_shader(
            &params,
            resource_manager,
            &mut self.program,
            as_compute,
            false,
        );

        let other_uses_local = other
            .program
            .used_features
            .contains(FeatureFlags::LOCAL_MEMORY);
        resource_manager.set_current_local_memory(other.local_memory_size, other_uses_local);

        let other_attr_usage = other.program.attribute_usage.clone();
        let other_params = translator::EmitShaderParams {
            definitions: &other.definitions,
            attribute_usage: &other_attr_usage,
            gpu_accessor: Arc::clone(&other.gpu_accessor),
            stage: other.definitions.stage,
            options: &other.options,
            clip_distances_written: merged_clip,
        };
        let (other_code, a_start, mut resource_manager) = translator::emit_shader(
            &other_params,
            resource_manager,
            &mut other.program,
            as_compute,
            true,
        );

        let combined = translator::combine(&other_code, &code, a_start as usize);

        let merged_features = self.program.used_features | other.program.used_features;

        self.translate_inner(
            combined,
            &mut resource_manager,
            merged_features,
            merged_clip,
            as_compute,
        )
    }

    /// Emits the functions of an Ampere Task or Mesh shader as compute. Returns their
    /// control flow graphs, the register usage of all but the main function, and the
    /// resources that they have so far.
    fn emit_ampere_mesh(
        &mut self,
        cfg: &AmpereMeshStageKind,
        layout: &AmpereStageMemoryLayout,
        record: Option<&MeshRecordLayout>,
        compute_defs: &ShaderDefinitions,
    ) -> (
        Vec<ControlFlowGraph>,
        Vec<Option<register_usage::FunctionRegisterUsage>>,
        ResourceManager,
    ) {
        let reservations = ResourceReservations::new(false, true);
        let mut resource_manager = ResourceManager::new(
            self.definitions.stage,
            Arc::clone(&self.gpu_accessor),
            Some(reservations),
        );
        resource_manager.setup_ampere_mesh_buffers();

        let uses_local = self
            .program
            .used_features
            .contains(FeatureFlags::LOCAL_MEMORY);
        resource_manager.set_current_local_memory(self.local_memory_size, uses_local);
        resource_manager.set_current_shared_memory(layout.total_smem_bytes, true);
        self.check_shared_memory_size(layout.total_smem_bytes);
        // This runs as a compute shader, but with the constant buffers of a graphics stage.
        resource_manager.disallow_computed_handles();
        let loop_var_id = resource_manager.add_private_u32("mesh_loop_idx");

        let attr_usage = self.program.attribute_usage.clone();
        let params = translator::EmitShaderParams {
            definitions: compute_defs,
            attribute_usage: &attr_usage,
            gpu_accessor: Arc::clone(&self.gpu_accessor),
            stage: ShaderStage::Compute,
            options: &self.options,
            clip_distances_written: 0,
        };
        let (functions, mut resource_manager) = translator::emit_ampere_mesh_shader(
            &params,
            resource_manager,
            &mut self.program,
            cfg,
            layout,
            record,
            loop_var_id,
        );

        let func_count = functions.len();
        let mut cfgs: Vec<ControlFlowGraph> = Vec::with_capacity(func_count);
        let mut frus: Vec<Option<register_usage::FunctionRegisterUsage>> =
            Vec::with_capacity(func_count);

        for (i, fc) in functions.into_iter().enumerate() {
            let mut cfg_graph = ControlFlowGraph::create(fc.code);
            let fru = if i != 0 {
                Some(register_usage::run_pass(&mut cfg_graph))
            } else {
                None
            };
            cfgs.push(cfg_graph);
            frus.push(fru);
        }

        detect_unknown_storage_writes(&cfgs, &mut resource_manager);

        (cfgs, frus, resource_manager)
    }

    /// Translates an Ampere Task or Mesh shader into a compute [`ShaderProgram`].
    ///
    /// Preserves the original graphics stage in `ShaderProgramInfo::stage`
    /// (`Vertex` for Task / Mesh-only, `TessellationEvaluation` for Mesh-with-Task)
    /// so bindings map to the matching graphics descriptor slots, while emitting
    /// a Compute SPIR-V module using the `VtgAsCompute` reserved buffer layout.
    ///
    /// `ShaderProgramInfo::geometry_max_output_vertices` of a Mesh shader is the number of
    /// vertex records that each workgroup has room for
    /// ([`MeshWorkgroupOutput::vertices`]).
    pub fn translate_ampere_mesh(
        &mut self,
        cfg: &AmpereMeshStageKind,
        layout: &AmpereStageMemoryLayout,
        record: Option<&MeshRecordLayout>,
    ) -> ShaderProgram {
        let compute_defs = ShaderDefinitions::compute(
            ShaderStage::Compute,
            cfg.thread_count().max(1) as i32,
            1,
            1,
        );
        let (mut cfgs, frus, mut resource_manager) =
            self.emit_ampere_mesh(cfg, layout, record, &compute_defs);

        // Run SSA, optimizer, and compute transform passes (including
        // SharedStoreSmallIntCas for ISBEWR.MAP.U8 byte writes).
        let mut used_features = self.program.used_features | FeatureFlags::SHARED_MEMORY;
        let func_count = cfgs.len();

        let fru_vec: Vec<register_usage::FunctionRegisterUsage> = frus
            .iter()
            .map(|f| {
                f.clone().unwrap_or(register_usage::FunctionRegisterUsage {
                    in_arguments: vec![],
                    out_arguments: vec![],
                })
            })
            .collect();

        let mut placeholder_funcs: Vec<IrFunction> = Vec::with_capacity(func_count);
        for _ in 0..func_count {
            placeholder_funcs.push(IrFunction::new(vec![], String::new(), false, 0, 0));
        }
        let mut hfm = HelperFunctionManager::new(placeholder_funcs, ShaderStage::Compute);

        for i in 0..func_count {
            let cfg_graph = &mut cfgs[i];
            let mut in_args = 0;
            let mut out_args = 0;
            if i != 0 {
                if let Some(ref fru) = frus[i] {
                    in_args = fru.in_arguments.len() as i32;
                    out_args = fru.out_arguments.len() as i32;
                }
            }

            if !cfg_graph.blocks.is_empty() {
                register_usage::fixup_calls(&mut cfg_graph.blocks, &fru_vec);
                dominance::find_dominators(cfg_graph);
                dominance::find_dominance_frontiers(&mut cfg_graph.blocks);
                ssa::rename(&mut cfg_graph.blocks);

                let mut ctx = TransformContext {
                    hfm: &mut hfm,
                    blocks: &mut cfg_graph.blocks,
                    definitions: &compute_defs,
                    resource_manager: &mut resource_manager,
                    gpu_accessor: self.gpu_accessor.as_ref(),
                    target_api: self.options.target_api,
                    target_language: self.options.target_language,
                    stage: ShaderStage::Compute,
                    used_features: &mut used_features,
                    is_ampere: self.options.flags.contains(TranslationFlags::AMPERE),
                };

                optimizer::run_pass(&mut ctx);
                transform_passes::run_pass(&mut ctx);
            }

            hfm.function_list_mut()[i] = IrFunction::new(
                std::mem::take(&mut cfg_graph.blocks),
                format!("fun{i}"),
                false,
                in_args,
                out_args,
            );
        }

        let mut funcs = hfm.into_function_list();

        let mut program = self.generate(
            &mut funcs,
            &self.program.attribute_usage,
            &compute_defs,
            &self.definitions,
            &mut resource_manager,
            used_features,
            0,
        );

        if let (
            AmpereMeshStageKind::Mesh {
                max_vertices,
                max_primitives,
                indices_per_prim,
                ..
            },
            Some(record),
        ) = (cfg, record)
        {
            let output = MeshWorkgroupOutput::new(
                *max_vertices,
                *max_primitives,
                *indices_per_prim,
                record.uses_indexed_emission(*indices_per_prim),
            );
            program.info.geometry_max_output_vertices = output.vertices as i32;
        }

        program
    }

    /// Generates the passthrough Vertex Shader paired with an emulated Ampere
    /// Mesh shader, unpacking flat records from `SB 0` into Vulkan VS outputs.
    ///
    /// # Panics
    ///
    /// Panics if the internal mesh-record layout produces an invalid SPIR-V or
    /// GLSL shader program.
    #[must_use]
    pub fn generate_mesh_passthrough_vs(
        &self,
        record: &crate::translation::mesh_emulation::MeshRecordLayout,
    ) -> ShaderProgram {
        use crate::structured_ir::definitions::{
            BufferDefinition, BufferLayout, StructureField, StructureType,
        };
        use crate::translation::aggregate_type::AggregateType;
        use crate::translation::emitter_context::EmitterContext;
        use crate::translation::mesh_emulation::emit_mesh_passthrough_vs_ir;
        use crate::translation::shader_header::MeshOutputComp;
        use crate::translation::target::TargetApi;

        let reservations = ResourceReservations::new(false, true);
        let sb0_binding = reservations.vertex_output_storage_buffer_binding;

        let mut attribute_usage = AttributeUsage::new();
        for field in &record.fields {
            if let MeshOutputComp::UserDefined { location, .. } = field.comp {
                attribute_usage.set_output_user_attribute(u32::from(location));
            }
        }

        let mut resource_manager =
            ResourceManager::new(ShaderStage::Vertex, Arc::clone(&self.gpu_accessor), None);
        let sb0_struct = StructureType::new(vec![StructureField::new(
            AggregateType::ARRAY | AggregateType::U32,
            "data".to_owned(),
            0,
        )]);
        resource_manager
            .properties
            .add_or_update_storage_buffer(BufferDefinition::new(
                BufferLayout::Std430,
                1,
                sb0_binding,
                "mesh_vertex_in".to_owned(),
                sb0_struct,
            ));

        let mut definitions = ShaderDefinitions::graphics(
            ShaderStage::Vertex,
            self.gpu_accessor.query_graphics_state(),
            false,
            1,
            crate::enums::OutputTopology::PointList,
            0,
        );
        definitions.last_in_vertex_pipeline = true;

        let mut ctx = EmitterContext::new();
        ctx.definitions = definitions.clone();
        ctx.options = self.options;
        ctx.attribute_usage = attribute_usage.clone();
        ctx.set_gpu_accessor(Arc::clone(&self.gpu_accessor));
        ctx.set_resource_manager(resource_manager);

        emit_mesh_passthrough_vs_ir(
            &mut ctx,
            record,
            sb0_binding,
            self.options.target_api == TargetApi::OpenGl,
            definitions.point_size(),
        );

        let mut resource_manager = ctx
            .take_resource_manager()
            .expect("ResourceManager missing");
        let cfg = ControlFlowGraph::create(ctx.get_operations());
        let mut funcs = vec![IrFunction::new(cfg.blocks, "main".to_owned(), false, 0, 0)];

        let mut used_features = FeatureFlags::NONE;
        if record.uses_rt_layer {
            used_features |= FeatureFlags::RT_LAYER;
        }

        self.generate(
            &mut funcs,
            &attribute_usage,
            &definitions,
            &definitions,
            &mut resource_manager,
            used_features,
            record.clip_distances_written,
        )
    }

    // -- Internal translate pipeline --------------------------------------

    fn translate_inner(
        &self,
        functions: Vec<FunctionCode>,
        resource_manager: &mut ResourceManager,
        mut used_features: FeatureFlags,
        clip_distances_written: u8,
        as_compute: bool,
    ) -> ShaderProgram {
        static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF.get_or_init(|| std::env::var_os("RYUJINX_SHADER_PROF").is_some());
        let t_total = prof.then(std::time::Instant::now);
        let mut t_cfg_us = 0u128;
        let mut t_dom_us = 0u128;
        let mut t_ssa_us = 0u128;
        let mut t_opt_us = 0u128;
        let mut t_xform_us = 0u128;

        if as_compute {
            used_features |= FeatureFlags::VTG_AS_COMPUTE;
            // This runs as a compute shader, but with the constant buffers of a graphics
            // stage.
            resource_manager.disallow_computed_handles();
        }

        let func_count = functions.len();
        let mut cfgs: Vec<ControlFlowGraph> = Vec::with_capacity(func_count);
        let mut frus: Vec<Option<register_usage::FunctionRegisterUsage>> =
            Vec::with_capacity(func_count);

        for (i, fc) in functions.into_iter().enumerate() {
            let t0 = prof.then(std::time::Instant::now);
            let mut cfg = ControlFlowGraph::create(fc.code);
            let fru = if i != 0 {
                Some(register_usage::run_pass(&mut cfg))
            } else {
                None
            };
            if let Some(t) = t0 {
                t_cfg_us += t.elapsed().as_micros();
            }
            cfgs.push(cfg);
            frus.push(fru);
        }

        detect_unknown_storage_writes(&cfgs, resource_manager);

        // Build the FRU slice for fixup (needs non-Option version).
        let fru_vec: Vec<register_usage::FunctionRegisterUsage> = frus
            .iter()
            .map(|f| {
                f.clone().unwrap_or(register_usage::FunctionRegisterUsage {
                    in_arguments: vec![],
                    out_arguments: vec![],
                })
            })
            .collect();

        // The helper-function manager owns the function list, mirroring the C#
        // `Translator.Translate` where `funcs` is shared with the
        // `HelperFunctionManager`: helper functions generated during the
        // optimization passes are appended AFTER the `func_count` placeholders,
        // so their ids continue past the real functions and they flow into the
        // structured program (and codegen) alongside them.
        let mut placeholder_funcs: Vec<IrFunction> = Vec::with_capacity(func_count);
        for _ in 0..func_count {
            placeholder_funcs.push(IrFunction::new(vec![], String::new(), false, 0, 0));
        }
        let mut hfm = HelperFunctionManager::new(placeholder_funcs, self.definitions.stage);

        for i in 0..func_count {
            let cfg = &mut cfgs[i];

            let mut in_args = 0;
            let mut out_args = 0;

            if i != 0 {
                if let Some(ref fru) = frus[i] {
                    in_args = fru.in_arguments.len() as i32;
                    out_args = fru.out_arguments.len() as i32;
                }
            }

            if !cfg.blocks.is_empty() {
                register_usage::fixup_calls(&mut cfg.blocks, &fru_vec);

                let t0 = prof.then(std::time::Instant::now);
                dominance::find_dominators(cfg);
                dominance::find_dominance_frontiers(&mut cfg.blocks);
                if let Some(t) = t0 {
                    t_dom_us += t.elapsed().as_micros();
                }

                let t0 = prof.then(std::time::Instant::now);
                ssa::rename(&mut cfg.blocks);
                if let Some(t) = t0 {
                    t_ssa_us += t.elapsed().as_micros();
                }

                let mut ctx = TransformContext {
                    hfm: &mut hfm,
                    blocks: &mut cfg.blocks,
                    definitions: &self.definitions,
                    resource_manager,
                    gpu_accessor: self.gpu_accessor.as_ref(),
                    target_api: self.options.target_api,
                    target_language: self.options.target_language,
                    stage: self.definitions.stage,
                    used_features: &mut used_features,
                    is_ampere: self.options.flags.contains(TranslationFlags::AMPERE),
                };

                let t0 = prof.then(std::time::Instant::now);
                optimizer::run_pass(&mut ctx);
                if let Some(t) = t0 {
                    t_opt_us += t.elapsed().as_micros();
                }
                let t0 = prof.then(std::time::Instant::now);
                transform_passes::run_pass(&mut ctx);
                if let Some(t) = t0 {
                    t_xform_us += t.elapsed().as_micros();
                }
            }

            hfm.function_list_mut()[i] = IrFunction::new(
                std::mem::take(&mut cfg.blocks),
                format!("fun{i}"),
                false,
                in_args,
                out_args,
            );
        }

        // Real functions + the helper functions appended during optimization.
        let mut funcs = hfm.into_function_list();

        let t0 = prof.then(std::time::Instant::now);
        let program = self.generate(
            &mut funcs,
            &self.program.attribute_usage,
            &self.get_definitions(as_compute),
            &self.definitions,
            resource_manager,
            used_features,
            clip_distances_written,
        );
        if let Some(t_all) = t_total {
            let total_ms = t_all.elapsed().as_millis();
            if total_ms >= 20 {
                let gen_us = t0.map_or(0, |t| t.elapsed().as_micros());
                eprintln!(
                    "[shader-prof] size={}B total={}ms cfg={}ms dom={}ms ssa={}ms opt={}ms xform={}ms gen={}ms",
                    self.size,
                    total_ms,
                    t_cfg_us / 1000,
                    t_dom_us / 1000,
                    t_ssa_us / 1000,
                    t_opt_us / 1000,
                    t_xform_us / 1000,
                    gen_us / 1000,
                );
            }
        }
        program
    }

    // -- Code generation --------------------------------------------------

    /// Computes the hash that identifies the code of the shader in the log.
    fn code_hash(&self) -> Hash128 {
        let code = self.gpu_accessor.get_code(self.address, self.size);
        let code = &code[..code.len().min(self.size as usize / size_of::<u64>())];
        let code: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        Hash128::compute(&code)
    }

    /// Logs that the shader has control barriers that had to be omitted, as the
    /// host does not support them in divergent control flow.
    fn log_omitted_barriers(&self, stage: ShaderStage) {
        self.gpu_accessor.log(&format!(
            "{stage:?} shader {} at 0x{:x} has divergent barriers that can not be made uniform, \
             using memory barriers instead.",
            self.code_hash(),
            self.address,
        ));
    }

    /// Logs if an Ampere Task or Mesh shader needs more shared memory than the host
    /// supports.
    fn check_shared_memory_size(&self, size: i32) {
        let max_size = self
            .gpu_accessor
            .query_host_maximum_compute_shared_memory_size();
        if max_size > 0 && size > max_size {
            self.gpu_accessor.log(&format!(
                "{:?} shader {} at 0x{:x} needs {size} bytes of shared memory for mesh shader \
                 emulation, but the host only supports {max_size} bytes.",
                self.definitions.stage,
                self.code_hash(),
                self.address,
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        funcs: &mut [IrFunction],
        attribute_usage: &AttributeUsage,
        definitions: &ShaderDefinitions,
        original_definitions: &ShaderDefinitions,
        resource_manager: &mut ResourceManager,
        used_features: FeatureFlags,
        clip_distances_written: u8,
    ) -> ShaderProgram {
        use crate::enums::OutputTopology;

        static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF.get_or_init(|| std::env::var_os("RYUJINX_SHADER_PROF").is_some());
        let t_struct = prof.then(std::time::Instant::now);
        let (mut s_info, mut arena) = structured_program::make_structured_program(
            funcs,
            attribute_usage,
            definitions.clone(),
            resource_manager,
            self.options.target_language,
            self.options.flags.contains(TranslationFlags::DEBUG_MODE),
        );
        let struct_ms = t_struct.map_or(0, |t| t.elapsed().as_millis());

        let geom_verts = match original_definitions.output_topology {
            OutputTopology::LineStrip => 2,
            OutputTopology::TriangleStrip => 3,
            OutputTopology::PointList => 1,
        };

        let uses_hmma = s_info
            .functions
            .iter()
            .any(|f| f.name.starts_with("Hmma") || f.name.starts_with("Imma"));

        let info = ShaderProgramInfo {
            c_buffers: resource_manager.get_constant_buffer_descriptors(),
            s_buffers: resource_manager.get_storage_buffer_descriptors(),
            textures: resource_manager.get_texture_descriptors(true),
            images: resource_manager.get_image_descriptors(true),
            stage: original_definitions.stage,
            geometry_vertices_per_primitive: geom_verts,
            geometry_max_output_vertices: original_definitions.max_output_vertices,
            threads_per_input_primitive: original_definitions.threads_per_input_primitive,
            uses_frag_coord: used_features.contains(FeatureFlags::FRAG_COORD_XY),
            uses_instance_id: used_features.contains(FeatureFlags::INSTANCE_ID),
            uses_draw_parameters: used_features.contains(FeatureFlags::DRAW_PARAMETERS),
            uses_rt_layer: used_features.contains(FeatureFlags::RT_LAYER),
            clip_distances_written,
            fragment_output_map: original_definitions.omap_targets,
            uses_global_bda: resource_manager.uses_global_bda,
            uses_global_bda_write: resource_manager.uses_global_bda_write,
            uses_hmma,
        };

        // Emulated geometry stages lowered to compute (Ampere Task/Mesh and
        // VtgAsCompute) write clip-space `Position` into a storage buffer rather
        // than a `BuiltIn::Position` output variable, so `Decoration::Invariant`
        // cannot shield them from driver FMA contraction/reassociation. Keep
        // `NoContraction` on their FP ops so Z-prepass and color-pass mesh
        // shaders match bit-for-bit under `DepthCompareOp::Equal`.
        let is_emulated_geometry_compute = definitions.stage == ShaderStage::Compute
            && original_definitions.stage != ShaderStage::Compute;

        let host_caps = HostCapabilities {
            reduced_precision: !is_emulated_geometry_compute
                && self.gpu_accessor.query_host_reduced_precision(),
            supports_fragment_shader_interlock: self
                .gpu_accessor
                .query_host_supports_fragment_shader_interlock(),
            supports_fragment_shader_ordering_intel: self
                .gpu_accessor
                .query_host_supports_fragment_shader_ordering_intel(),
            supports_geometry_shader_passthrough: self
                .gpu_accessor
                .query_host_supports_geometry_shader_passthrough(),
            supports_shader_ballot: self.gpu_accessor.query_host_supports_shader_ballot(),
            supports_shader_barrier_divergence: self
                .gpu_accessor
                .query_host_supports_shader_barrier_divergence(),
            supports_shader_float16: self.gpu_accessor.query_host_supports_shader_float16(),
            supports_demote_to_helper_invocation: self
                .gpu_accessor
                .query_host_supports_demote_to_helper_invocation(),
            supports_subgroup_quad: self.gpu_accessor.query_host_supports_subgroup_quad(),
            supports_buffer_device_address: self
                .gpu_accessor
                .query_host_supports_buffer_device_address(),
            supports_shader_float64: self.gpu_accessor.query_host_supports_shader_float64(),
            supports_shader_non_uniform_indexing: self
                .gpu_accessor
                .query_host_supports_shader_non_uniform_indexing(),
            supports_texture_shadow_lod: self.gpu_accessor.query_host_supports_texture_shadow_lod(),
            supports_viewport_mask: self.gpu_accessor.query_host_supports_viewport_mask(),
            subgroup_size: self.gpu_accessor.query_host_subgroup_size(),
            maximum_compute_shared_memory_size: self
                .gpu_accessor
                .query_host_maximum_compute_shared_memory_size(),
        };

        if definitions.stage == ShaderStage::Compute
            && !host_caps.supports_shader_barrier_divergence
        {
            let demotion = demote_divergent_barriers(
                &mut s_info,
                &mut arena,
                &mut resource_manager.properties,
                [
                    definitions.compute_local_size_x,
                    definitions.compute_local_size_y,
                    definitions.compute_local_size_z,
                ],
            );
            if demotion == BarrierDemotion::BailedOut {
                self.log_omitted_barriers(original_definitions.stage);
            }
        }

        let parameters = CodeGenParameters {
            attribute_usage,
            definitions,
            properties: &resource_manager.properties,
            host_capabilities: &host_caps,
            target_api: self.options.target_api,
        };

        match self.options.target_language {
            TargetLanguage::Glsl => {
                let code = glsl::generate(&s_info, &arena, &parameters);
                ShaderProgram::from_glsl(info, code)
            }
            TargetLanguage::Spirv => {
                let mut s_info_mut = s_info;
                let t_spv = prof.then(std::time::Instant::now);
                let binary = spirv::generate(&mut s_info_mut, &arena, &parameters);
                if let Some(t) = t_spv {
                    let spv_ms = t.elapsed().as_millis();
                    if struct_ms >= 20 || spv_ms >= 20 {
                        eprintln!(
                            "  [gen-split] struct={}ms spirv={}ms funcs={} out={}B",
                            struct_ms,
                            spv_ms,
                            s_info_mut.functions.len(),
                            binary.len(),
                        );
                    }
                }
                ShaderProgram::from_spirv(info, binary)
            }
            TargetLanguage::Arb => panic!(
                "unsupported target language: {:?}",
                self.options.target_language
            ),
        }
    }

    // -- Resource manager creation ----------------------------------------

    fn create_resource_manager(&self, vertex_as_compute: bool) -> ResourceManager {
        let reservations = if vertex_as_compute {
            self.get_resource_reservations()
        } else {
            self.get_resource_reservations_internal()
        };
        let mut rm = ResourceManager::new(
            self.definitions.stage,
            Arc::clone(&self.gpu_accessor),
            Some(reservations),
        );

        if self.is_transform_feedback_emulated() {
            use crate::structured_ir::definitions::{
                BufferDefinition, BufferLayout, StructureField, StructureType,
            };
            use crate::translation::aggregate_type::AggregateType;
            use crate::translation::resource_reservations::TFE_BUFFERS_COUNT;

            let tfe_struct = StructureType::new(vec![StructureField::new(
                AggregateType::ARRAY | AggregateType::U32,
                "data".to_owned(),
                0,
            )]);

            for i in 0..TFE_BUFFERS_COUNT {
                if let Some(ref res) = rm.reservations {
                    let binding = res.get_tfe_buffer_storage_buffer_binding(i);
                    let buf = BufferDefinition::new(
                        BufferLayout::Std430,
                        1,
                        binding,
                        format!("tfe_data{i}"),
                        tfe_struct.clone(),
                    )
                    .with_flags(crate::enums::BufferUsageFlags::WRITE);
                    rm.properties.add_or_update_storage_buffer(buf);
                }
            }
        }

        if vertex_as_compute {
            use crate::constants::VertexInfoBuffer;
            use crate::enums::SamplerType;
            use crate::structured_ir::definitions::{
                BufferDefinition, BufferLayout, StructureField, StructureType, TextureDefinition,
            };
            use crate::translation::aggregate_type::AggregateType;

            if let Some(ref res) = rm.reservations {
                // Constant buffer for vertex info.
                let vertex_info_cb_binding = res.vertex_info_constant_buffer_binding;
                let vertex_info_buf = BufferDefinition::new(
                    BufferLayout::Std140,
                    0,
                    vertex_info_cb_binding,
                    "vb_info".to_owned(),
                    VertexInfoBuffer::get_structure_type(),
                );
                rm.properties.add_or_update_constant_buffer(vertex_info_buf);

                // Storage buffer for vertex output.
                let vertex_output_struct = StructureType::new(vec![StructureField::new(
                    AggregateType::ARRAY | AggregateType::FP32,
                    "data".to_owned(),
                    0,
                )]);

                let vertex_output_sb_binding = res.vertex_output_storage_buffer_binding;
                let vertex_output_buf = BufferDefinition::new(
                    BufferLayout::Std430,
                    1,
                    vertex_output_sb_binding,
                    "vertex_output".to_owned(),
                    vertex_output_struct.clone(),
                )
                .with_flags(crate::enums::BufferUsageFlags::WRITE);
                rm.properties
                    .add_or_update_storage_buffer(vertex_output_buf);

                if self.definitions.stage == ShaderStage::Vertex {
                    // Index buffer texture.
                    let ib_sb = res.get_index_buffer_texture_set_and_binding();
                    let index_buf = TextureDefinition::simple(
                        ib_sb.set_index,
                        ib_sb.binding,
                        "ib_data".to_owned(),
                        SamplerType::TEXTURE_BUFFER,
                    );
                    rm.properties.add_or_update_texture(index_buf);

                    // Vertex buffer textures for each used input attribute.
                    let mut input_map = self.program.attribute_usage.used_input_attributes;
                    while input_map != 0 {
                        let location = input_map.trailing_zeros() as i32;
                        let sb = res.get_vertex_buffer_texture_set_and_binding(location);
                        let va_buf = TextureDefinition::simple(
                            sb.set_index,
                            sb.binding,
                            format!("vb_data{location}"),
                            SamplerType::TEXTURE_BUFFER,
                        );
                        rm.properties.add_or_update_texture(va_buf);
                        input_map &= !(1 << location);
                    }
                } else if self.definitions.stage == ShaderStage::Geometry {
                    // Topology remap buffer texture.
                    let trb_sb = res.get_topology_remap_buffer_texture_set_and_binding();
                    let remap_buf = TextureDefinition::simple(
                        trb_sb.set_index,
                        trb_sb.binding,
                        "trb_data".to_owned(),
                        SamplerType::TEXTURE_BUFFER,
                    );
                    rm.properties.add_or_update_texture(remap_buf);

                    // Geometry vertex output storage buffer.
                    let geo_vertex_binding = res.geometry_vertex_output_storage_buffer_binding;
                    let geo_vertex_buf = BufferDefinition::new(
                        BufferLayout::Std430,
                        1,
                        geo_vertex_binding,
                        "geometry_vb_output".to_owned(),
                        vertex_output_struct,
                    )
                    .with_flags(crate::enums::BufferUsageFlags::WRITE);
                    rm.properties.add_or_update_storage_buffer(geo_vertex_buf);

                    // Geometry index output storage buffer.
                    let gib_struct = StructureType::new(vec![StructureField::new(
                        AggregateType::ARRAY | AggregateType::U32,
                        "data".to_owned(),
                        0,
                    )]);
                    let geo_index_binding = res.geometry_index_output_storage_buffer_binding;
                    let geo_index_buf = BufferDefinition::new(
                        BufferLayout::Std430,
                        1,
                        geo_index_binding,
                        "geometry_ib_output".to_owned(),
                        gib_struct,
                    )
                    .with_flags(crate::enums::BufferUsageFlags::WRITE);
                    rm.properties.add_or_update_storage_buffer(geo_index_buf);
                }
            }

            rm.set_vertex_as_compute_local_memories(
                self.definitions.stage,
                self.definitions.input_topology(),
            );
        }

        rm
    }

    fn get_definitions(&self, vertex_as_compute: bool) -> ShaderDefinitions {
        if vertex_as_compute {
            ShaderDefinitions::compute(ShaderStage::Compute, 32, 32, 1)
        } else {
            self.definitions.clone()
        }
    }

    /// Returns resource reservations for vertex-as-compute.
    #[must_use]
    pub fn get_resource_reservations(&self) -> ResourceReservations {
        let io_usage = self.get_io_usage();
        let combined = if self.definitions.gp_passthrough {
            io_usage.combine(self.vertex_output)
        } else {
            io_usage
        };

        ResourceReservations::with_io(
            self.gpu_accessor.as_ref(),
            self.is_transform_feedback_emulated(),
            true,
            Some(self.vertex_output),
            combined,
        )
    }

    fn get_resource_reservations_internal(&self) -> ResourceReservations {
        ResourceReservations::new(self.is_transform_feedback_emulated(), false)
    }

    /// Sets the vertex output map from a vertex context (for geometry-as-compute).
    pub fn set_vertex_output_map_for_geometry_as_compute(&mut self, vertex_ctx: &Self) {
        self.vertex_output = vertex_ctx.get_io_usage();
    }

    fn get_io_usage(&self) -> IoUsage {
        IoUsage::new(
            self.program.used_features,
            self.program.clip_distances_written,
            self.program.attribute_usage.used_output_attributes as i32,
        )
    }

    /// Generates a passthrough vertex shader that reads the outputs emitted by
    /// a vertex-as-compute or geometry-as-compute shader from its output
    /// storage buffer and forwards them to the rasterizer.
    ///
    /// Corresponds to C# `TranslatorContext.GenerateVertexPassthroughForCompute`.
    #[must_use]
    pub fn generate_vertex_passthrough_for_compute(&self) -> ShaderProgram {
        use crate::constants::VertexInfoBuffer;
        use crate::ir::{IoVariable, StorageKind};
        use crate::structured_ir::definitions::{
            BufferDefinition, BufferLayout, StructureField, StructureType,
        };
        use crate::translation::aggregate_type::AggregateType;
        use crate::translation::emitter_context::{EmitterContext, const_f, const_val, label};
        use crate::translation::target::TargetApi;

        let mut attribute_usage = AttributeUsage::new();
        let mut resource_manager =
            ResourceManager::new(ShaderStage::Vertex, Arc::clone(&self.gpu_accessor), None);

        let reservations = self.get_resource_reservations();
        let vertex_info_cb_binding = reservations.vertex_info_constant_buffer_binding;

        if self.stage() == ShaderStage::Vertex {
            let vertex_info_buf = BufferDefinition::new(
                BufferLayout::Std140,
                0,
                vertex_info_cb_binding,
                "vb_info".to_owned(),
                VertexInfoBuffer::get_structure_type(),
            );
            resource_manager
                .properties
                .add_or_update_constant_buffer(vertex_info_buf);
        }

        let vertex_input_struct = StructureType::new(vec![StructureField::new(
            AggregateType::ARRAY | AggregateType::FP32,
            "data".to_owned(),
            0,
        )]);

        let vertex_data_sb_binding = reservations.vertex_output_storage_buffer_binding;
        let vertex_output_buf = BufferDefinition::new(
            BufferLayout::Std430,
            1,
            vertex_data_sb_binding,
            "vb_input".to_owned(),
            vertex_input_struct,
        );
        resource_manager
            .properties
            .add_or_update_storage_buffer(vertex_output_buf);

        let mut ctx = EmitterContext::new();

        let mut vertex_index = if self.options.target_api == TargetApi::OpenGl {
            ctx.load_io(StorageKind::Input, IoVariable::VertexId as i32, None)
        } else {
            ctx.load_io(StorageKind::Input, IoVariable::VertexIndex as i32, None)
        };

        if self.stage() == ShaderStage::Vertex {
            // `VertexInfoBufferField::VertexCounts == 0`.
            let vertex_count = ctx.load_binding_2(
                StorageKind::ConstantBuffer,
                vertex_info_cb_binding,
                const_val(0),
                const_val(0),
            );

            let instance_id = if self.options.target_api == TargetApi::OpenGl {
                ctx.load_io(StorageKind::Input, IoVariable::InstanceId as i32, None)
            } else {
                ctx.load_io(StorageKind::Input, IoVariable::InstanceIndex as i32, None)
            };

            let inst_offset = ctx.i_multiply(instance_id, vertex_count);
            vertex_index = ctx.i_add(inst_offset, vertex_index);
        } else if self.stage() == ShaderStage::Geometry {
            // Geometry-as-compute pads unused index slots with `0xFFFFFFFF`
            // (primitive restart sentinel). Hosts without list primitive
            // restart (e.g. MoltenVK `POINT_LIST`) pass `0xFFFFFFFF` straight
            // to the vertex shader as `gl_VertexIndex`, so emit a clipped
            // position and return before indexing into the output SSBO.
            let lbl_valid = label();
            let is_restart = ctx.i_compare_equal(vertex_index, const_val(-1));
            ctx.branch_if_false(lbl_valid, is_restart);
            for (comp, val) in [const_f(0.0), const_f(0.0), const_f(2.0), const_f(1.0)]
                .into_iter()
                .enumerate()
            {
                ctx.store_io_indexed(
                    StorageKind::Output,
                    &[
                        const_val(IoVariable::Position as i32),
                        const_val(comp as i32),
                        val,
                    ],
                );
            }
            ctx.return_void();
            ctx.mark_label(lbl_valid);
        }

        let base_offset = ctx.i_multiply(
            vertex_index,
            const_val(reservations.output_size_per_invocation),
        );

        emit_compute_output_passthrough(&mut ctx, &mut attribute_usage, &reservations, base_offset);

        let operations = ctx.get_operations();
        let cfg = ControlFlowGraph::create(operations);
        let mut funcs = vec![IrFunction::new(cfg.blocks, "main".to_owned(), false, 0, 0)];

        let (tf_outputs, tf_vec_map) =
            translator::get_transform_feedback_outputs(self.gpu_accessor.as_ref());

        let mut definitions = ShaderDefinitions::graphics(
            ShaderStage::Vertex,
            self.gpu_accessor.query_graphics_state(),
            false,
            1,
            crate::enums::OutputTopology::PointList,
            0,
        );
        definitions.last_in_vertex_pipeline = true;
        if let Some(tf_outputs) = tf_outputs {
            definitions.set_transform_feedback(tf_vec_map, tf_outputs);
        }

        self.generate(
            &mut funcs,
            &attribute_usage,
            &definitions,
            &definitions,
            &mut resource_manager,
            FeatureFlags::NONE,
            0,
        )
    }

    /// Generates a passthrough geometry shader that forwards every vertex
    /// attribute and remaps the layer output attribute into `gl_Layer` when
    /// the host does not support `VK_EXT_shader_viewport_index_layer` /
    /// `GL_ARB_shader_viewport_layer_array` on vertex/tessellation stages.
    ///
    /// Corresponds to C# `TranslatorContext.GenerateGeometryPassthrough`.
    #[must_use]
    pub fn generate_geometry_passthrough(&self) -> ShaderProgram {
        use crate::enums::{InputTopology, OutputTopology};
        use crate::ir::{IoVariable, StorageKind};
        use crate::translation::attribute_consts::USER_ATTRIBUTE_BASE;
        use crate::translation::emitter_context::{EmitterContext, const_val};

        let mut output_attributes_mask = self.program.attribute_usage.used_output_attributes;
        let layer_output_attr = self.layer_output_attribute;

        if self.layer_output_written && layer_output_attr >= USER_ATTRIBUTE_BASE as i32 {
            let bit = (layer_output_attr - USER_ATTRIBUTE_BASE as i32) / 16;
            if (0..32).contains(&bit) {
                output_attributes_mask |= 1u32 << bit;
            }
        }

        let (output_topology, max_output_vertices) = match self.definitions.input_topology() {
            InputTopology::Points => (OutputTopology::PointList, 1),
            InputTopology::Lines | InputTopology::LinesAdjacency => (OutputTopology::LineStrip, 2),
            _ => (OutputTopology::TriangleStrip, 3),
        };

        let attribute_usage = AttributeUsage::new();
        let mut resource_manager =
            ResourceManager::new(ShaderStage::Geometry, Arc::clone(&self.gpu_accessor), None);

        let mut ctx = EmitterContext::new();

        for v in 0..max_output_vertices {
            let mut out_attrs_mask = output_attributes_mask;
            while out_attrs_mask != 0 {
                let attr_index = out_attrs_mask.trailing_zeros() as i32;
                out_attrs_mask &= !(1u32 << attr_index);

                for c in 0..4i32 {
                    let attr = USER_ATTRIBUTE_BASE as i32 + attr_index * 16 + c * 4;
                    let value = ctx.load_io_indexed(
                        StorageKind::Input,
                        &[
                            const_val(IoVariable::UserDefined as i32),
                            const_val(attr_index),
                            const_val(v),
                            const_val(c),
                        ],
                    );

                    if self.layer_output_written && attr == layer_output_attr {
                        ctx.store_io(StorageKind::Output, IoVariable::Layer as i32, None, value);
                    } else {
                        ctx.store_io_indexed(
                            StorageKind::Output,
                            &[
                                const_val(IoVariable::UserDefined as i32),
                                const_val(attr_index),
                                const_val(c),
                                value,
                            ],
                        );
                    }
                }
            }

            for c in 0..4i32 {
                let value = ctx.load_io_indexed(
                    StorageKind::Input,
                    &[
                        const_val(IoVariable::Position as i32),
                        const_val(v),
                        const_val(c),
                    ],
                );
                ctx.store_io_indexed(
                    StorageKind::Output,
                    &[const_val(IoVariable::Position as i32), const_val(c), value],
                );
            }

            ctx.emit_vertex();
        }

        ctx.end_primitive();

        let operations = ctx.get_operations();
        let cfg = ControlFlowGraph::create(operations);
        let mut funcs = vec![IrFunction::new(cfg.blocks, "main".to_owned(), false, 0, 0)];

        let definitions = ShaderDefinitions::graphics(
            ShaderStage::Geometry,
            self.gpu_accessor.query_graphics_state(),
            false,
            1,
            output_topology,
            max_output_vertices,
        );

        self.generate(
            &mut funcs,
            &attribute_usage,
            &definitions,
            &definitions,
            &mut resource_manager,
            FeatureFlags::RT_LAYER,
            0,
        )
    }

    /// Generates a passthrough tessellation control shader when a guest binds a
    /// tessellation evaluation shader without a tessellation control shader.
    ///
    /// Forwards per-vertex `Position` (plus `PointSize` and any `ClipDistance`
    /// slots written by the vertex shader) and the intersection of vertex
    /// outputs and tessellation evaluation inputs
    /// (`vs_used_outputs & tes_used_inputs`), and populates
    /// `TessellationLevelOuter[0..4]` and `TessellationLevelInner[0..2]` from
    /// `SupportBuffer`.
    #[must_use]
    pub fn generate_tessellation_control_passthrough(
        &self,
        patch_vertices: i32,
        tes_used_inputs: u32,
    ) -> ShaderProgram {
        use crate::constants::{SUPPORT_BUFFER_BINDING, support_buffer_field};
        use crate::enums::OutputTopology;
        use crate::ir::{IoVariable, StorageKind};
        use crate::translation::emitter_context::{EmitterContext, const_val, label};

        let output_vertices = patch_vertices.clamp(1, 32);
        let mut attribute_usage = AttributeUsage::new();
        let mut resource_manager = ResourceManager::new(
            ShaderStage::TessellationControl,
            Arc::clone(&self.gpu_accessor),
            None,
        );

        let mut ctx = EmitterContext::new();
        let invocation_id = ctx.load_io(StorageKind::Input, IoVariable::InvocationId as i32, None);

        for c in 0..4i32 {
            let value = ctx.load_io_indexed(
                StorageKind::Input,
                &[
                    const_val(IoVariable::Position as i32),
                    invocation_id,
                    const_val(c),
                ],
            );
            ctx.store_io_indexed(
                StorageKind::Output,
                &[
                    const_val(IoVariable::Position as i32),
                    invocation_id,
                    const_val(c),
                    value,
                ],
            );
        }

        if self
            .program
            .used_features
            .contains(FeatureFlags::POINT_SIZE)
        {
            let point_size = ctx.load_io(
                StorageKind::Input,
                IoVariable::PointSize as i32,
                Some(invocation_id),
            );
            ctx.store_io(
                StorageKind::Output,
                IoVariable::PointSize as i32,
                Some(invocation_id),
                point_size,
            );
        }

        let mut clip_mask = self.program.clip_distances_written;
        while clip_mask != 0 {
            let clip_idx = clip_mask.trailing_zeros() as i32;
            clip_mask &= !(1u8 << clip_idx);
            let clip_val = ctx.load_io_indexed(
                StorageKind::Input,
                &[
                    const_val(IoVariable::ClipDistance as i32),
                    invocation_id,
                    const_val(clip_idx),
                ],
            );
            ctx.store_io_indexed(
                StorageKind::Output,
                &[
                    const_val(IoVariable::ClipDistance as i32),
                    invocation_id,
                    const_val(clip_idx),
                    clip_val,
                ],
            );
        }

        let mut attr_mask = self.program.attribute_usage.used_output_attributes & tes_used_inputs;
        while attr_mask != 0 {
            let attr_index = attr_mask.trailing_zeros() as i32;
            attr_mask &= !(1u32 << attr_index);
            attribute_usage.set_output_user_attribute(attr_index as u32);

            for c in 0..4i32 {
                let value = ctx.load_io_indexed(
                    StorageKind::Input,
                    &[
                        const_val(IoVariable::UserDefined as i32),
                        const_val(attr_index),
                        invocation_id,
                        const_val(c),
                    ],
                );
                ctx.store_io_indexed(
                    StorageKind::Output,
                    &[
                        const_val(IoVariable::UserDefined as i32),
                        const_val(attr_index),
                        invocation_id,
                        const_val(c),
                        value,
                    ],
                );
            }
        }

        let is_inv0 = ctx.i_compare_equal(invocation_id, const_val(0));
        let lbl_done = label();
        ctx.branch_if_false(lbl_done, is_inv0);

        for i in 0..4i32 {
            let outer_level = ctx.load_binding_2(
                StorageKind::ConstantBuffer,
                SUPPORT_BUFFER_BINDING as i32,
                const_val(support_buffer_field::TESS_OUTER_LEVEL),
                const_val(i),
            );
            ctx.store_io_indexed(
                StorageKind::OutputPerPatch,
                &[
                    const_val(IoVariable::TessellationLevelOuter as i32),
                    const_val(i),
                    outer_level,
                ],
            );
        }

        for i in 0..2i32 {
            let inner_level = ctx.load_binding_2(
                StorageKind::ConstantBuffer,
                SUPPORT_BUFFER_BINDING as i32,
                const_val(support_buffer_field::TESS_INNER_LEVEL),
                const_val(i),
            );
            ctx.store_io_indexed(
                StorageKind::OutputPerPatch,
                &[
                    const_val(IoVariable::TessellationLevelInner as i32),
                    const_val(i),
                    inner_level,
                ],
            );
        }

        ctx.mark_label(lbl_done);

        let operations = ctx.get_operations();
        let cfg = ControlFlowGraph::create(operations);
        let mut funcs = vec![IrFunction::new(cfg.blocks, "main".to_owned(), false, 0, 0)];

        let mut definitions = ShaderDefinitions::graphics(
            ShaderStage::TessellationControl,
            self.gpu_accessor.query_graphics_state(),
            false,
            output_vertices,
            OutputTopology::PointList,
            0,
        );
        definitions.last_in_vertex_pipeline = false;

        self.generate(
            &mut funcs,
            &attribute_usage,
            &definitions,
            &definitions,
            &mut resource_manager,
            FeatureFlags::NONE,
            self.program.clip_distances_written,
        )
    }
}

/// Tells the resource manager if there might be writes to storage buffers in any function
/// but the main one.
///
/// Which storage buffers a function writes to is only known once that function was
/// optimized, but the ones before it have to know if there might be any.
fn detect_unknown_storage_writes(
    cfgs: &[ControlFlowGraph],
    resource_manager: &mut ResourceManager,
) {
    if cfgs
        .iter()
        .skip(1)
        .any(|cfg| has_global_memory_writes(&cfg.blocks))
    {
        resource_manager.set_has_unknown_storage_writes();
    }
}

/// Computes the fragment shader GPR index holding `oDepth` (`gl_FragDepth`).
///
/// On NVIDIA Maxwell through Ampere, each render target with at least one
/// enabled component bit in `omap_targets` occupies a full 4-register color
/// block (`R[base..base+3]`), followed by the sample-mask slot (`R[base]`)
/// and the depth register (`R[base + 1]`). Counting set bits instead of
/// enabled render targets reads the wrong register whenever any target has a
/// partial component mask (e.g. `0x7` RGB-only or `0x1000f0f0` RT1+RT3+RT7.r).
#[must_use]
pub(crate) const fn depth_output_register(omap_targets: i32) -> i32 {
    let mask = omap_targets as u32;
    let mut active_targets = 0i32;
    let mut rt = 0u32;
    while rt < 8 {
        if (mask & (0xfu32 << (rt * 4))) != 0 {
            active_targets += 1;
        }
        rt += 1;
    }
    active_targets * 4 + 1
}

/// Computes the fragment shader GPR index holding the coverage mask output
/// (`gl_SampleMask[0]`), which is the slot between the colors and the depth.
#[must_use]
pub(crate) const fn sample_mask_output_register(omap_targets: i32) -> i32 {
    depth_output_register(omap_targets) - 1
}

/// Emits the part of the passthrough vertex shader for compute that copies all
/// outputs of the vertex at `base_offset` from the output storage buffer.
fn emit_compute_output_passthrough(
    ctx: &mut crate::translation::emitter_context::EmitterContext,
    attribute_usage: &mut AttributeUsage,
    reservations: &ResourceReservations,
    base_offset: crate::ir::Operand,
) {
    use crate::ir::{IoVariable, StorageKind};
    use crate::translation::emitter_context::const_val;

    // Sort deterministically by offset so generated shaders are reproducible.
    let mut sorted_offsets: Vec<_> = reservations
        .offsets()
        .iter()
        .filter(|(io_def, _)| io_def.storage_kind == StorageKind::Output)
        .collect();
    sorted_offsets.sort_by_key(|(io_def, off)| {
        (
            **off,
            io_def.io_variable as u32,
            io_def.location,
            io_def.component,
        )
    });

    // As for other vertex shaders, no clip distance may be left undefined if any is written.
    let clip_distances_written = sorted_offsets
        .iter()
        .filter(|(io_def, _)| io_def.io_variable == IoVariable::ClipDistance)
        .fold(0u8, |written, (io_def, _)| written | 1 << io_def.component);
    if clip_distances_written != 0 {
        translator::initialize_clip_distances(ctx, !clip_distances_written);
    }

    for (io_def, &input_offset) in sorted_offsets {
        let vertex_offset = if input_offset != 0 {
            ctx.i_add(base_offset, const_val(input_offset))
        } else {
            base_offset
        };
        let value = ctx.load_binding_2(
            StorageKind::StorageBuffer,
            reservations.vertex_output_storage_buffer_binding,
            const_val(0),
            vertex_offset,
        );

        if io_def.io_variable == IoVariable::UserDefined {
            ctx.store_io_indexed(
                StorageKind::Output,
                &[
                    const_val(io_def.io_variable as i32),
                    const_val(io_def.location),
                    const_val(io_def.component),
                    value,
                ],
            );
            attribute_usage.set_output_user_attribute(io_def.location as u32);
        } else if ResourceReservations::is_vector_or_array_variable(io_def.io_variable) {
            ctx.store_io_indexed(
                StorageKind::Output,
                &[
                    const_val(io_def.io_variable as i32),
                    const_val(io_def.component),
                    value,
                ],
            );
        } else {
            ctx.store_io(StorageKind::Output, io_def.io_variable as i32, None, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use ryujinx_common::hash::Hash128;

    use super::{
        AmpereMeshStageKind, TranslatorContext, depth_output_register,
        emit_compute_output_passthrough,
    };
    use crate::decoders::decoded_program::{DecodedFunction, DecodedProgram};
    use crate::descriptors::SetBindingPair;
    use crate::enums::{OutputTopology, ShaderStage};
    use crate::gpu_accessor::GpuAccessor;
    use crate::ir::{
        BasicBlock, Instruction, IoVariable, IrFunction, IrNode, Operation, StorageKind,
    };
    use crate::program::GpuGraphicsState;
    use crate::translation::attribute_usage::AttributeUsage;
    use crate::translation::emitter_context::{EmitterContext, const_f, const_val};
    use crate::translation::feature_flags::FeatureFlags;
    use crate::translation::io_usage::IoUsage;
    use crate::translation::mesh_emulation::compute_stage_memory_layout;
    use crate::translation::resource_reservations::ResourceReservations;
    use crate::translation::shader_definitions::ShaderDefinitions;
    use crate::translation::target::TranslationFlags;
    use crate::translation::translation_options::TranslationOptions;
    use crate::translation::translator;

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
    fn depth_output_register_counts_four_regs_per_active_render_target() {
        assert_eq!(depth_output_register(0x0000_0000), 1);
        assert_eq!(depth_output_register(0x0000_000f), 5);
        // Partial component mask on RT0 (RGB-only) still reserves 4 color regs.
        assert_eq!(depth_output_register(0x0000_0007), 5);
        assert_eq!(depth_output_register(0x0000_0030), 5);
        assert_eq!(depth_output_register(0x0000_010f), 9);
        // TotK S2 far-terrain MRT (RT1=RGBA, RT3=RGBA, RT7=R -> 3 active RTs -> R13).
        assert_eq!(depth_output_register(0x1000_f0f0), 13);
        assert_eq!(depth_output_register(-1), 33);
    }

    #[test]
    fn create_resource_manager_vertex_as_compute_populates_io_offsets() {
        let mut attr_usage = AttributeUsage::new();
        attr_usage.set_output_user_attribute(0);
        let mut funcs = HashMap::new();
        funcs.insert(0, DecodedFunction::new(0));
        let program = DecodedProgram::new(0, funcs, attr_usage, FeatureFlags::NONE, 0, 0);
        let definitions = ShaderDefinitions::graphics(
            ShaderStage::Vertex,
            GpuGraphicsState::default(),
            false,
            1,
            OutputTopology::PointList,
            0,
        );
        let ctx = TranslatorContext::new(
            0,
            0,
            0,
            definitions,
            Box::new(TestGpuAccessor),
            TranslationOptions::default(),
            program,
        );

        let rm_vac = ctx.create_resource_manager(true);
        let res_vac = rm_vac
            .reservations
            .as_ref()
            .expect("vertex_as_compute reservations present");
        assert!(
            !res_vac.offsets().is_empty(),
            "vertex_as_compute must populate I/O offset map"
        );
        assert!(res_vac.output_size_per_invocation > 0);
        assert_eq!(res_vac.vertex_info_constant_buffer_binding, 1);
        assert!(
            res_vac
                .try_get_offset_component(StorageKind::Output, IoVariable::Position, 0)
                .is_some()
        );
        assert!(res_vac.try_get_offset(StorageKind::Output, 0, 0).is_some());

        let rm_normal = ctx.create_resource_manager(false);
        let res_normal = rm_normal
            .reservations
            .as_ref()
            .expect("normal reservations present");
        assert!(res_normal.offsets().is_empty());
    }

    fn decode_spirv_words(bytes: &[u8]) -> Vec<(u32, Vec<u32>)> {
        assert!(bytes.len() >= 20 && bytes.len().is_multiple_of(4));
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(words[0], 0x0723_0203, "invalid SPIR-V magic");
        let mut ops = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let len = (words[i] >> 16) as usize;
            assert!(len >= 1 && i + len <= words.len());
            ops.push((words[i] & 0xFFFF, words[i + 1..i + len].to_vec()));
            i += len;
        }
        assert_eq!(i, words.len());
        ops
    }

    #[test]
    fn generate_tessellation_control_passthrough_emits_valid_spirv() {
        use crate::translation::target::{TargetApi, TargetLanguage, TranslationFlags};
        use spv_generator::spirv;

        let mut attr_usage = AttributeUsage::new();
        attr_usage.set_output_user_attribute(0);
        attr_usage.set_output_user_attribute(2);
        attr_usage.set_output_user_attribute(5);
        let mut funcs = HashMap::new();
        funcs.insert(0, DecodedFunction::new(0));
        let program = DecodedProgram::new(
            0,
            funcs,
            attr_usage,
            FeatureFlags::POINT_SIZE,
            0b0000_0101,
            0,
        );
        let definitions = ShaderDefinitions::graphics(
            ShaderStage::Vertex,
            GpuGraphicsState::default(),
            false,
            1,
            OutputTopology::PointList,
            0,
        );
        let options = TranslationOptions {
            target_language: TargetLanguage::Spirv,
            target_api: TargetApi::Vulkan,
            flags: TranslationFlags::NONE,
        };
        let ctx = TranslatorContext::new(
            0,
            0,
            0,
            definitions,
            Box::new(TestGpuAccessor),
            options,
            program,
        );

        let tes_inputs = (1u32 << 0) | (1u32 << 2) | (1u32 << 7);
        let tcs = ctx.generate_tessellation_control_passthrough(3, tes_inputs);
        assert_eq!(tcs.info.stage, ShaderStage::TessellationControl);
        assert_eq!(tcs.info.threads_per_input_primitive, 3);

        let bytes = tcs.binary_code.as_deref().expect("SPIR-V binary expected");
        let ops = decode_spirv_words(bytes);

        // EntryPoint must use ExecutionModel::TessellationControl.
        assert!(ops.iter().any(|(op, args)| {
            *op == spirv::Op::EntryPoint as u32
                && args.first().copied() == Some(spirv::ExecutionModel::TessellationControl as u32)
        }));

        // ExecutionMode OutputVertices == 3.
        assert!(ops.iter().any(|(op, args)| {
            *op == spirv::Op::ExecutionMode as u32
                && args.len() >= 3
                && args[1] == spirv::ExecutionMode::OutputVertices as u32
                && args[2] == 3
        }));

        // Collect all OpDecorate BuiltIn, Patch, and Location decorations.
        let mut builtin_ids: HashMap<u32, u32> = HashMap::new();
        let mut patch_ids = std::collections::HashSet::new();
        let mut location_ids: HashMap<u32, Vec<u32>> = HashMap::new();
        for (op, args) in &ops {
            if *op == spirv::Op::Decorate as u32 && args.len() >= 2 {
                let target = args[0];
                let dec = args[1];
                if dec == spirv::Decoration::BuiltIn as u32 && args.len() >= 3 {
                    builtin_ids.insert(args[2], target);
                } else if dec == spirv::Decoration::Patch as u32 {
                    patch_ids.insert(target);
                } else if dec == spirv::Decoration::Location as u32 && args.len() >= 3 {
                    location_ids.entry(args[2]).or_default().push(target);
                }
            }
        }

        // InvocationId, TessLevelOuter (Patch), TessLevelInner (Patch).
        assert!(builtin_ids.contains_key(&(spirv::BuiltIn::InvocationId as u32)));
        let outer_id = *builtin_ids
            .get(&(spirv::BuiltIn::TessLevelOuter as u32))
            .expect("TessLevelOuter must be declared");
        assert!(
            patch_ids.contains(&outer_id),
            "TessLevelOuter must be decorated with Patch"
        );
        let inner_id = *builtin_ids
            .get(&(spirv::BuiltIn::TessLevelInner as u32))
            .expect("TessLevelInner must be declared");
        assert!(
            patch_ids.contains(&inner_id),
            "TessLevelInner must be decorated with Patch"
        );

        // Only intersection of VS outputs {0, 2, 5} and TES inputs {0, 2, 7} => {0, 2} forwarded (input + output each).
        assert_eq!(location_ids.get(&0).map(Vec::len), Some(2));
        assert_eq!(location_ids.get(&2).map(Vec::len), Some(2));
        assert!(!location_ids.contains_key(&5));
        assert!(!location_ids.contains_key(&7));

        // Clamping patch_vertices to [1, 32].
        let tcs_min = ctx.generate_tessellation_control_passthrough(0, 0);
        assert_eq!(tcs_min.info.threads_per_input_primitive, 1);
        let tcs_max = ctx.generate_tessellation_control_passthrough(64, 0);
        assert_eq!(tcs_max.info.threads_per_input_primitive, 32);
    }

    #[test]
    fn generate_vertex_passthrough_for_compute_guards_restart_index_for_geometry() {
        use crate::translation::target::{TargetApi, TargetLanguage, TranslationFlags};
        use spv_generator::spirv;

        let mut attr_usage = AttributeUsage::new();
        attr_usage.set_output_user_attribute(0);
        let mut funcs = HashMap::new();
        funcs.insert(0, DecodedFunction::new(0));
        let program = DecodedProgram::new(0, funcs, attr_usage, FeatureFlags::NONE, 0, 0);
        let definitions = ShaderDefinitions::graphics(
            ShaderStage::Geometry,
            GpuGraphicsState::default(),
            false,
            1,
            OutputTopology::PointList,
            4,
        );
        let options = TranslationOptions {
            target_language: TargetLanguage::Spirv,
            target_api: TargetApi::Vulkan,
            flags: TranslationFlags::NONE,
        };
        let ctx = TranslatorContext::new(
            0,
            0,
            0,
            definitions,
            Box::new(TestGpuAccessor),
            options,
            program,
        );

        let vs = ctx.generate_vertex_passthrough_for_compute();
        let bytes = vs.binary_code.as_deref().expect("SPIR-V binary expected");
        let ops = decode_spirv_words(bytes);

        // Must compare gl_VertexIndex == 0xFFFFFFFF and branch around the SSBO load.
        assert!(ops.iter().any(|(op, _)| *op == spirv::Op::IEqual as u32));
        assert!(
            ops.iter()
                .any(|(op, _)| *op == spirv::Op::SelectionMerge as u32)
        );
        assert!(
            ops.iter()
                .any(|(op, _)| *op == spirv::Op::BranchConditional as u32)
        );
        // Constant 0xFFFF_FFFF (-1) and clipped Z = 2.0f32 must appear in the module.
        assert!(ops.iter().any(|(op, args)| {
            *op == spirv::Op::Constant as u32 && args.get(2).copied() == Some(u32::MAX)
        }));
        assert!(ops.iter().any(|(op, args)| {
            *op == spirv::Op::Constant as u32 && args.get(2).copied() == Some(2.0f32.to_bits())
        }));
    }

    /// Accessor for a shader that only has the given code, which keeps all logged messages.
    struct LogGpuAccessor {
        /// Address of the code.
        address: u64,
        code: Vec<u64>,
        max_shared_memory_size: i32,
        messages: Arc<Mutex<Vec<String>>>,
    }

    impl GpuAccessor for LogGpuAccessor {
        fn log(&self, message: &str) {
            self.messages.lock().unwrap().push(message.to_string());
        }

        fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
            let first = (address - self.address) as usize / size_of::<u64>();
            self.code.get(first..).unwrap_or_default()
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

        fn query_host_maximum_compute_shared_memory_size(&self) -> i32 {
            self.max_shared_memory_size
        }

        fn query_host_supports_shader_barrier_divergence(&self) -> bool {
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
    fn omitted_barriers_are_logged_with_the_shader_hash() {
        let barrier = || IrNode::Op(Operation::with_dest(Instruction::BARRIER, None, vec![]));
        for is_divergent in [false, true] {
            let messages = Arc::new(Mutex::new(Vec::new()));
            // Accessors may return more code than what was asked for.
            let accessor = LogGpuAccessor {
                address: 0x1000,
                code: vec![1, 2, 3],
                max_shared_memory_size: i32::MAX,
                messages: messages.clone(),
            };
            let definitions = ShaderDefinitions::compute(ShaderStage::Compute, 8, 1, 1);
            let attr_usage = AttributeUsage::new();
            let functions = HashMap::from([(0, DecodedFunction::new(0))]);
            let program =
                DecodedProgram::new(0, functions, attr_usage.clone(), FeatureFlags::NONE, 0, 0);
            let ctx = TranslatorContext::new(
                0x1000,
                16,
                0,
                definitions.clone(),
                Box::new(accessor),
                TranslationOptions::default(),
                program,
            );

            // Helper functions can be called from divergent control flow.
            let mut blocks = [BasicBlock::with_index(0), BasicBlock::with_index(0)];
            blocks[usize::from(is_divergent)].append(barrier());
            let [main, helper] = blocks.map(|mut block| {
                let inst = Instruction::RETURN;
                block.append(IrNode::Op(Operation::with_dest(inst, None, vec![])));
                IrFunction::new(vec![block], "fun".to_string(), false, 0, 0)
            });
            let mut resource_manager = ctx.create_resource_manager(false);
            ctx.generate(
                &mut [main, helper],
                &attr_usage,
                &definitions,
                &definitions,
                &mut resource_manager,
                FeatureFlags::NONE,
                0,
            );

            let messages = messages.lock().unwrap();
            assert_eq!(messages.len(), usize::from(is_divergent));
            if let Some(message) = messages.first() {
                let code = [1_u64.to_le_bytes(), 2_u64.to_le_bytes()].concat();
                let hash = Hash128::compute(&code).to_string();
                assert!(message.starts_with(&format!("Compute shader {hash} at 0x1000")));
            }
        }
    }

    /// `EXIT`
    const EXIT: [u64; 2] = [0x94d | 7 << 12, 7 << 23];

    /// Decodes an Ampere shader without a header.
    fn decode_ampere(code: &[[u64; 2]], accessor: LogGpuAccessor) -> TranslatorContext {
        let accessor = LogGpuAccessor {
            code: code.concat(),
            ..accessor
        };
        let options = TranslationOptions {
            flags: TranslationFlags::COMPUTE | TranslationFlags::AMPERE,
            ..TranslationOptions::default()
        };
        translator::create_context(0, Box::new(accessor), options)
    }

    const TASK: AmpereMeshStageKind = AmpereMeshStageKind::Task {
        thread_count: 32,
        payload_bytes: 128,
        local_buffer_bytes: 128,
    };

    #[test]
    fn ampere_mesh_translation_detects_unknown_storage_writes() {
        // CALL to the function after EXIT, which is 16 bytes past the next instruction.
        let call = [0x944 | 7 << 12 | (16 / 4) << 34, 0];
        // STG.32 [R2], R4
        let store = [
            0x386 | 7 << 12 | 4 << 16 | 2 << 24 | 4 << 32,
            4 << 9 | 1 << 8,
        ];
        let nop = [0x918 | 7 << 12, 0];
        let ret = [0x950 | 7 << 12, 7 << 23];

        for (body, has_writes) in [(nop, false), (store, true)] {
            let accessor = LogGpuAccessor {
                address: 0,
                code: Vec::new(),
                max_shared_memory_size: i32::MAX,
                messages: Arc::default(),
            };
            let mut ctx = decode_ampere(&[call, EXIT, body, ret], accessor);
            let layout = compute_stage_memory_layout(&TASK, false);
            let defs = ShaderDefinitions::compute(ShaderStage::Compute, 32, 1, 1);
            let (cfgs, _, mut resource_manager) = ctx.emit_ampere_mesh(&TASK, &layout, None, &defs);
            assert_eq!(cfgs.len(), 2);

            // No storage buffer counts as read only if there are any unknown writes.
            let binding = resource_manager
                .try_get_storage_buffer_binding(0, 0x40, false)
                .unwrap();
            let source = resource_manager.try_get_read_only_storage_buffer_source(binding);
            assert_eq!(source.is_none(), has_writes);

            let program = ctx.translate_ampere_mesh(&TASK, &layout, None);
            let words = decode_spirv_words(&program.binary_code.unwrap());
            // `OpFunction`
            assert!(words.iter().any(|(opcode, _)| *opcode == 54));
        }
    }

    #[test]
    fn excessive_shared_memory_of_mesh_shaders_is_logged() {
        let layout = compute_stage_memory_layout(&TASK, false);
        let size = layout.total_smem_bytes;
        // Hosts that don't tell their limit report 0.
        for (max_size, is_logged) in [(size - 1, true), (size, false), (0, false)] {
            let messages = Arc::new(Mutex::new(Vec::new()));
            let accessor = LogGpuAccessor {
                address: 0,
                code: Vec::new(),
                max_shared_memory_size: max_size,
                messages: messages.clone(),
            };
            let mut ctx = decode_ampere(&[EXIT], accessor);
            ctx.translate_ampere_mesh(&TASK, &layout, None);

            let messages: Vec<String> = std::mem::take(&mut *messages.lock().unwrap())
                .into_iter()
                .filter(|message| message.contains("shared memory"))
                .collect();
            assert_eq!(messages.len(), usize::from(is_logged));
            if let Some(message) = messages.first() {
                let code = EXIT.map(u64::to_le_bytes).concat();
                let hash = Hash128::compute(&code).to_string();
                assert!(message.contains(&hash));
                assert!(message.contains(&format!("needs {size} bytes")));
                assert!(message.contains(&format!("only supports {max_size} bytes")));
            }
        }
    }

    #[test]
    fn compute_output_passthrough_writes_all_clip_distances_or_none() {
        for (written, expected) in [(0, 0), (0b1, 8), (0b1010_0000, 8)] {
            let usage = IoUsage::new(FeatureFlags::NONE, written, 0);
            let reservations =
                ResourceReservations::with_io(&TestGpuAccessor, false, true, None, usage);
            let mut ctx = EmitterContext::new();
            emit_compute_output_passthrough(
                &mut ctx,
                &mut AttributeUsage::new(),
                &reservations,
                const_val(0),
            );

            let ops = ctx.get_operations();
            let clip_distance = const_val(IoVariable::ClipDistance as i32);
            let mut zeroed = 0u8;
            let mut elements = Vec::new();
            for op in ops.iter().filter_map(IrNode::as_operation) {
                if op.inst == Instruction::STORE && *op.source(0) == clip_distance {
                    let element = op.source(1).value;
                    elements.push(element);
                    zeroed |= u8::from(*op.source(2) == const_f(0.0)) << element;
                }
            }
            elements.sort_unstable();
            assert_eq!(elements, (0..expected).collect::<Vec<_>>());
            assert_eq!(zeroed, if written == 0 { 0 } else { !written });
        }
    }
}
