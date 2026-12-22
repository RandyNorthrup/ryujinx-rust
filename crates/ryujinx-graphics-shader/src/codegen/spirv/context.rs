// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SPIR-V code generation context.
//!
//! Owns the [`spv_generator::Module`] and holds all declaration dictionaries,
//! block state, and convenience methods needed during code generation.

#![allow(clippy::too_many_lines)]
#![allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]

use std::collections::{HashMap, HashSet};

use spv_generator::{Module, Word};

use crate::codegen::parameters::CodeGenParameters;
use crate::descriptors::SetBindingPair;
use crate::enums::SamplerType;
use crate::ir::Instruction;
use crate::structured_ir::ast_node::{AstArena, AstBlockType, AstNodeData, NodeId};
use crate::structured_ir::definitions::IoDefinition;
use crate::structured_ir::shader_properties::ShaderProperties;
use crate::structured_ir::structured_function::StructuredFunction;
use crate::structured_ir::structured_program_info::StructuredProgramInfo;
use crate::translation::aggregate_type::AggregateType;
use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::host_capabilities::HostCapabilities;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::target::TargetApi;

use super::types::{ImageDeclaration, SamplerDeclaration};

// -----------------------------------------------------------------------
// Block label state
// -----------------------------------------------------------------------

/// Manages pre-allocated labels for a single AST block.
struct BlockState {
    entry_count: usize,
    labels: Vec<Word>,
}

impl BlockState {
    const fn new() -> Self {
        Self {
            entry_count: 0,
            labels: Vec::new(),
        }
    }

    fn get_label(&mut self, module: &mut Module, index: usize) -> Word {
        while index >= self.labels.len() {
            let id = module.id();
            self.labels.push(id);
        }
        self.labels[index]
    }

    fn get_next_label(&mut self, module: &mut Module) -> Word {
        self.get_label(module, self.entry_count)
    }

    fn get_next_label_auto_increment(&mut self, module: &mut Module) -> Word {
        let index = self.entry_count;
        self.entry_count += 1;
        self.get_label(module, index)
    }
}

// -----------------------------------------------------------------------
// CodeGenContext
// -----------------------------------------------------------------------

/// Maximum number of native `Hmma*` calls merged into one `DontUnroll` batch
/// loop in `main()`.
pub const HMMA_BATCH_MAX: usize = 64;

/// Reusable `Function`-scope scratch arrays for batching repeated `Hmma*`
/// helper calls inside a single basic block of `main()`.
#[derive(Clone, Copy)]
pub struct HmmaBatchScratch {
    /// Up to 10 `[u32; HMMA_BATCH_MAX]` input-argument arrays.
    pub arg_arrs: [Word; 10],
    /// Up to 4 `[u32; HMMA_BATCH_MAX]` return-element arrays.
    pub res_arrs: [Word; 4],
    /// `OpTypePointer Function u32` for array-element `OpAccessChain`.
    pub ptr_u32: Word,
}

/// Central context for SPIR-V code generation.
///
/// Owns the SPIR-V module and all declaration lookup tables.
pub struct CodeGenContext<'a> {
    /// The SPIR-V module being built.
    pub module: Module,

    /// The structured program info.
    pub info: &'a StructuredProgramInfo,

    /// The AST arena (read-only reference for node traversal).
    pub arena: &'a AstArena,

    // -- Parameters from CodeGenParameters --
    /// Attribute usage information.
    pub attribute_usage: &'a AttributeUsage,
    /// Shader definitions.
    pub definitions: &'a ShaderDefinitions,
    /// Host capabilities.
    pub host_capabilities: &'a HostCapabilities,
    /// Target API.
    pub target_api: TargetApi,
    /// Shader properties (buffers, textures, images, memories).
    pub properties: &'a ShaderProperties,

    // -- Declaration dictionaries --
    /// Constant buffer binding -> variable ID.
    pub constant_buffers: HashMap<i32, Word>,
    /// Storage buffer binding -> variable ID.
    pub storage_buffers: HashMap<i32, Word>,
    /// Local memory id -> variable ID.
    pub local_memories: HashMap<i32, Word>,
    /// Shared memory id -> variable ID.
    pub shared_memories: HashMap<i32, Word>,

    /// Sampler set/binding -> type info.
    pub samplers_types: HashMap<SetBindingPair, SamplerType>,
    /// Sampler set/binding -> declaration.
    pub samplers: HashMap<SetBindingPair, SamplerDeclaration>,
    /// Image set/binding -> declaration.
    pub images: HashMap<SetBindingPair, ImageDeclaration>,

    /// Input I/O definition -> variable ID.
    pub inputs: HashMap<IoDefinition, Word>,
    /// Output I/O definition -> variable ID.
    pub outputs: HashMap<IoDefinition, Word>,
    /// Per-patch input I/O definition -> variable ID.
    pub inputs_per_patch: HashMap<IoDefinition, Word>,
    /// Per-patch output I/O definition -> variable ID.
    pub outputs_per_patch: HashMap<IoDefinition, Word>,

    // -- Function state --
    /// Current function being generated.
    pub current_function: Option<StructuredFunction>,
    /// Local variable `NodeId` -> SPIR-V variable `Word` (for multi-def / address-taken locals).
    locals: HashMap<NodeId, Word>,
    /// Single-def strictly-dominating locals emitted directly as SPIR-V SSA values (no `OpVariable`).
    ssa_locals: HashSet<NodeId>,
    /// Recorded SPIR-V SSA value `Word` for each SSA-promoted local once its assignment executes.
    ssa_local_values: HashMap<NodeId, Word>,
    /// Argument index -> SPIR-V parameter variable `Word`.
    func_args: HashMap<usize, Word>,
    /// Function index -> (`StructuredFunction`, SPIR-V function ID).
    functions: HashMap<usize, (StructuredFunction, Word)>,

    // -- Block / control flow state --
    /// Block `NodeId` -> pre-allocated label state.
    block_labels: HashMap<NodeId, BlockState>,
    /// Loop block `NodeId` -> (loop header label, continue target label).
    pub loop_targets: HashMap<NodeId, (Word, Word)>,
    /// Currently active block `NodeId`.
    pub current_block: Option<NodeId>,

    /// Whether we are generating the main (entry-point) function.
    pub is_main_function: bool,
    /// Whether the main function may have already returned.
    pub may_have_returned: bool,
    /// Barrier statement [`NodeId`]s in `main` proven workgroup-uniform (populated
    /// when `!host_capabilities.supports_shader_barrier_divergence`).
    pub uniform_barriers: std::collections::HashSet<NodeId>,
    /// Whether `SPV_EXT_descriptor_indexing` and its non-uniform capabilities
    /// have already been added to this SPIR-V module.
    pub was_non_uniform_access_declared: bool,
    /// Lazily-declared `(u64_block_ptr, u64_field_ptr, u32_block_ptr, u32_field_ptr)`
    /// `PhysicalStorageBuffer` pointer types for BDA page-table global memory helpers.
    pub bda_pointer_types: Option<(Word, Word, Word, Word)>,
    /// Lazily-declared `(u32_block_ptr, u32_field_ptr)` `Coherent` `PhysicalStorageBuffer`
    /// pointer types for spilled compute shared memory.
    pub smem_bda_pointer_types: Option<(Word, Word)>,
    /// Reusable `Function`-scope scratch arrays for batching repeated native
    /// `Hmma*` calls in `main()` into a single `DontUnroll` loop.
    pub hmma_batch_scratch: Option<HmmaBatchScratch>,
    /// Per-shared-memory BDA layout `(byte_offset, word_count)` when compute
    /// shared memory exceeds `host_capabilities.maximum_compute_shared_memory_size`.
    pub shared_mem_bda_layout: HashMap<i32, (u64, u32)>,
    /// Per-workgroup byte stride in the shared-memory BDA scratch buffer (`0` when on-chip).
    pub shared_mem_bda_stride_bytes: u64,
    /// Per-function SSA `u64` base address for the current workgroup's spilled
    /// shared-memory slice (`None` when shared memory fits in on-chip `Workgroup` SLM).
    pub current_shared_mem_bda_base: Option<Word>,
}

impl<'a> CodeGenContext<'a> {
    /// Creates a new SPIR-V code generation context.
    pub fn new(
        info: &'a StructuredProgramInfo,
        arena: &'a AstArena,
        parameters: &'a CodeGenParameters<'a>,
    ) -> Self {
        let module = Module::new(1, 3);
        Self {
            module,
            info,
            arena,
            attribute_usage: parameters.attribute_usage,
            definitions: parameters.definitions,
            host_capabilities: parameters.host_capabilities,
            target_api: parameters.target_api,
            properties: parameters.properties,
            constant_buffers: HashMap::new(),
            storage_buffers: HashMap::new(),
            local_memories: HashMap::new(),
            shared_memories: HashMap::new(),
            samplers_types: HashMap::new(),
            samplers: HashMap::new(),
            images: HashMap::new(),
            inputs: HashMap::new(),
            outputs: HashMap::new(),
            inputs_per_patch: HashMap::new(),
            outputs_per_patch: HashMap::new(),
            current_function: None,
            locals: HashMap::new(),
            ssa_locals: HashSet::new(),
            ssa_local_values: HashMap::new(),
            func_args: HashMap::new(),
            functions: HashMap::new(),
            block_labels: HashMap::new(),
            loop_targets: HashMap::new(),
            current_block: None,
            is_main_function: false,
            may_have_returned: false,
            uniform_barriers: std::collections::HashSet::new(),
            was_non_uniform_access_declared: false,
            bda_pointer_types: None,
            smem_bda_pointer_types: None,
            hmma_batch_scratch: None,
            shared_mem_bda_layout: HashMap::new(),
            shared_mem_bda_stride_bytes: 0,
            current_shared_mem_bda_base: None,
        }
    }

    /// Lazily creates and caches the `Block`-decorated `PhysicalStorageBuffer`
    /// pointer types `(u64_block_ptr, u64_field_ptr, u32_block_ptr, u32_field_ptr)`.
    pub fn ensure_bda_pointer_types(&mut self) -> (Word, Word, Word, Word) {
        if let Some(types) = self.bda_pointer_types {
            return types;
        }
        let u64_ty = self.module.type_int(64, 0);
        let u64_struct = self.module.type_struct([u64_ty]);
        self.module
            .decorate(u64_struct, spv_generator::spirv::Decoration::Block, []);
        self.module.member_decorate(
            u64_struct,
            0,
            spv_generator::spirv::Decoration::Offset,
            [spv_generator::Operand::LiteralBit32(0)],
        );
        let u64_block_ptr = self.module.type_pointer(
            None,
            spv_generator::spirv::StorageClass::PhysicalStorageBuffer,
            u64_struct,
        );
        let u64_field_ptr = self.module.type_pointer(
            None,
            spv_generator::spirv::StorageClass::PhysicalStorageBuffer,
            u64_ty,
        );

        let u32_ty = self.type_u32();
        let u32_struct = self.module.type_struct([u32_ty]);
        self.module
            .decorate(u32_struct, spv_generator::spirv::Decoration::Block, []);
        self.module.member_decorate(
            u32_struct,
            0,
            spv_generator::spirv::Decoration::Offset,
            [spv_generator::Operand::LiteralBit32(0)],
        );
        let u32_block_ptr = self.module.type_pointer(
            None,
            spv_generator::spirv::StorageClass::PhysicalStorageBuffer,
            u32_struct,
        );
        let u32_field_ptr = self.module.type_pointer(
            None,
            spv_generator::spirv::StorageClass::PhysicalStorageBuffer,
            u32_ty,
        );

        let types = (u64_block_ptr, u64_field_ptr, u32_block_ptr, u32_field_ptr);
        self.bda_pointer_types = Some(types);
        types
    }

    /// Lazily creates and caches `Coherent` `Block`-decorated `PhysicalStorageBuffer`
    /// pointer types `(u32_block_ptr, u32_field_ptr)` for spilled compute shared memory.
    pub fn ensure_smem_bda_pointer_types(&mut self) -> (Word, Word) {
        if let Some(types) = self.smem_bda_pointer_types {
            return types;
        }
        let u32_ty = self.type_u32();
        let u32_struct = self.module.type_struct([u32_ty]);
        self.module
            .decorate(u32_struct, spv_generator::spirv::Decoration::Block, []);
        self.module.member_decorate(
            u32_struct,
            0,
            spv_generator::spirv::Decoration::Offset,
            [spv_generator::Operand::LiteralBit32(0)],
        );
        self.module.member_decorate(
            u32_struct,
            0,
            spv_generator::spirv::Decoration::Coherent,
            [],
        );
        let u32_block_ptr = self.module.type_pointer(
            None,
            spv_generator::spirv::StorageClass::PhysicalStorageBuffer,
            u32_struct,
        );
        let u32_field_ptr = self.module.type_pointer(
            None,
            spv_generator::spirv::StorageClass::PhysicalStorageBuffer,
            u32_ty,
        );
        let types = (u32_block_ptr, u32_field_ptr);
        self.smem_bda_pointer_types = Some(types);
        types
    }

    // -- Function lifecycle ------------------------------------------------

    /// Begin generating a function.
    pub fn start_function(&mut self, is_main_function: bool) {
        self.is_main_function = is_main_function;
        self.may_have_returned = false;
        self.locals.clear();
        self.ssa_locals.clear();
        self.ssa_local_values.clear();
        self.func_args.clear();
    }

    /// Register the set of single-def strictly-dominating locals that are
    /// emitted directly as SPIR-V SSA values instead of `Function` variables.
    pub fn set_ssa_locals(&mut self, locals: HashSet<NodeId>) {
        self.ssa_locals = locals;
    }

    /// Returns whether `local_id` is promoted to a direct SPIR-V SSA value.
    #[must_use]
    pub fn is_ssa_local(&self, local_id: NodeId) -> bool {
        self.ssa_locals.contains(&local_id)
    }

    /// Record the SPIR-V SSA value `Word` produced by `local_id`'s single assignment.
    pub fn set_ssa_local_value(&mut self, local_id: NodeId, spv_val: Word) {
        self.ssa_local_values.insert(local_id, spv_val);
    }

    /// Register a local variable.
    pub fn declare_local(&mut self, local_id: NodeId, spv_local: Word) {
        self.locals.insert(local_id, spv_local);
    }

    /// Register a function parameter.
    pub fn declare_argument(&mut self, arg_index: usize, spv_arg: Word) {
        self.func_args.insert(arg_index, spv_arg);
    }

    /// Register a function definition.
    pub fn declare_function(
        &mut self,
        func_index: usize,
        function: StructuredFunction,
        spv_func: Word,
    ) {
        self.functions.insert(func_index, (function, spv_func));
    }

    /// Retrieve a declared function by index.
    #[must_use]
    pub fn get_function(&self, func_index: usize) -> &(StructuredFunction, Word) {
        &self.functions[&func_index]
    }

    // -- Block / label management ------------------------------------------

    /// Enter a block, emitting its next label.
    pub fn enter_block(&mut self, block: NodeId) {
        self.current_block = Some(block);
        let label = self.get_next_label_auto_increment(block);
        self.module.begin_block(Some(label)).expect("begin block");
    }

    /// Get the first label for a block.
    pub fn get_first_label(&mut self, block: NodeId) -> Word {
        let state = self
            .block_labels
            .entry(block)
            .or_insert_with(BlockState::new);
        state.get_label(&mut self.module, 0)
    }

    /// Get the next (not yet consumed) label for a block.
    pub fn get_next_label(&mut self, block: NodeId) -> Word {
        let state = self
            .block_labels
            .entry(block)
            .or_insert_with(BlockState::new);
        state.get_next_label(&mut self.module)
    }

    fn get_next_label_auto_increment(&mut self, block: NodeId) -> Word {
        let state = self
            .block_labels
            .entry(block)
            .or_insert_with(BlockState::new);
        state.get_next_label_auto_increment(&mut self.module)
    }

    /// Create a new block (emit branch to a fresh label, then begin that block).
    pub fn new_block(&mut self) -> Word {
        let label = self.module.id();
        self.module.branch(label).expect("branch");
        self.module.begin_block(Some(label)).expect("begin block");
        label
    }

    /// Collect all input/output variable IDs for the entry point interface.
    #[must_use]
    pub fn get_main_interface(&self) -> Vec<Word> {
        let mut interface = Vec::new();
        interface.extend(self.inputs.values());
        interface.extend(self.outputs.values());
        interface.extend(self.inputs_per_patch.values());
        interface.extend(self.outputs_per_patch.values());
        interface
    }

    // -- Value retrieval ---------------------------------------------------

    /// Get a SPIR-V value from an AST node, bitcasting to the requested type.
    pub fn get(&mut self, req_type: AggregateType, node: NodeId) -> Word {
        let data = self.arena.get(node).clone();
        match &data {
            // Texture operations are operations too (the C# `AstOperation`
            // match covers its `AstTextureOperation` subclass).
            AstNodeData::Operation { .. } | AstNodeData::TextureOperation { .. } => {
                let result = super::instructions::generate(self, node);
                self.bitcast_if_needed(req_type, result.result_type, result.value.unwrap_or(0))
            }
            AstNodeData::Operand(op_data) => match op_data.op_type {
                crate::ir::OperandType::Argument => {
                    self.get_argument(req_type, op_data.value as usize, op_data.var_type)
                }
                crate::ir::OperandType::Constant => self.get_constant(req_type, op_data.value),
                crate::ir::OperandType::LocalVariable => {
                    self.get_local(req_type, node, op_data.var_type)
                }
                crate::ir::OperandType::Undefined => self.get_undefined(req_type),
                _ => panic!("invalid operand type {:?}", op_data.op_type),
            },
            _ => panic!("unexpected AST node type for Get(): {data:?}"),
        }
    }

    /// Get a value and also return its type.
    pub fn get_with_type(&mut self, node: NodeId) -> (Word, AggregateType) {
        let data = self.arena.get(node).clone();
        match &data {
            AstNodeData::Operation { .. } | AstNodeData::TextureOperation { .. } => {
                let result = super::instructions::generate(self, node);
                (result.value.unwrap_or(0), result.result_type)
            }
            AstNodeData::Operand(op_data)
                if op_data.op_type == crate::ir::OperandType::LocalVariable =>
            {
                let var_type = op_data.var_type;
                let val = self.get_local(var_type, node, var_type);
                (val, var_type)
            }
            _ => panic!("unexpected AST node for GetWithType"),
        }
    }

    // -- Constant/undefined helpers ----------------------------------------

    fn get_undefined(&mut self, req_type: AggregateType) -> Word {
        let elem = req_type & AggregateType::ELEMENT_TYPE_MASK;
        match elem {
            AggregateType::BOOL => {
                let bool_ty = self.module.type_bool();
                self.module.constant_false(bool_ty)
            }
            AggregateType::FP32 => {
                let fp32_ty = self.type_fp32();
                self.module.constant_bit32(fp32_ty, 0)
            }
            AggregateType::FP64 => {
                let fp64_ty = self.type_fp64();
                self.module.constant_bit64(fp64_ty, 0)
            }
            _ => {
                let ty = self.get_type(req_type, 1);
                self.module.constant_bit32(ty, 0)
            }
        }
    }

    /// Create a constant from an operand value in the requested type.
    pub fn get_constant(&mut self, req_type: AggregateType, value: i32) -> Word {
        let elem = req_type & AggregateType::ELEMENT_TYPE_MASK;
        match elem {
            AggregateType::BOOL => {
                let bool_ty = self.module.type_bool();
                if value != 0 {
                    self.module.constant_true(bool_ty)
                } else {
                    self.module.constant_false(bool_ty)
                }
            }
            AggregateType::FP32 => {
                let fp32_ty = self.type_fp32();
                #[allow(clippy::cast_sign_loss)]
                self.module.constant_bit32(fp32_ty, value as u32)
            }
            AggregateType::FP64 => {
                let fp64_ty = self.type_fp64();
                // Reinterpret i32 bits as f32, then convert to f64 bits.
                let f = f32::from_bits(value as u32);
                let d = f64::from(f);
                self.module.constant_bit64(fp64_ty, d.to_bits())
            }
            AggregateType::S32 => {
                let s32_ty = self.type_s32();
                #[allow(clippy::cast_sign_loss)]
                self.module.constant_bit32(s32_ty, value as u32)
            }
            AggregateType::U32 => {
                let u32_ty = self.type_u32();
                #[allow(clippy::cast_sign_loss)]
                self.module.constant_bit32(u32_ty, value as u32)
            }
            _ => panic!("invalid constant type {req_type:?}"),
        }
    }

    // -- Local / argument access -------------------------------------------

    /// Get the SPIR-V pointer for a local variable.
    ///
    /// # Panics
    ///
    /// Panics when the local has no declaration in the current function
    /// (the C# dictionary access throws `KeyNotFoundException`).
    #[must_use]
    pub fn get_local_pointer(&self, local_id: NodeId) -> Word {
        *self
            .locals
            .get(&local_id)
            .unwrap_or_else(|| panic!("local {local_id:?} has no SPIR-V declaration"))
    }

    /// Get the SPIR-V pointer for a function argument.
    #[must_use]
    pub fn get_argument_pointer(&self, arg_index: usize) -> Word {
        self.func_args[&arg_index]
    }

    /// Load a local variable and bitcast to the destination type.
    ///
    /// For single-def SSA-promoted locals, reuses the recorded SSA value
    /// directly without emitting `OpLoad`.
    pub fn get_local(
        &mut self,
        dst_type: AggregateType,
        local_id: NodeId,
        src_type: AggregateType,
    ) -> Word {
        if let Some(val) = self.ssa_local_values.get(&local_id).copied() {
            return self.bitcast_if_needed(dst_type, src_type, val);
        }
        let ptr = self.get_local_pointer(local_id);
        let load_type = self.get_type(src_type, 1);
        let loaded = self.module.load(load_type, ptr, None).expect("load");
        self.bitcast_if_needed(dst_type, src_type, loaded)
    }

    /// Load a function argument and bitcast to the destination type.
    ///
    /// Input arguments (`arg_index < in_arguments.len()`) are passed by value,
    /// while output arguments are `Pointer Function` parameters loaded via `OpLoad`.
    pub fn get_argument(
        &mut self,
        dst_type: AggregateType,
        arg_index: usize,
        src_type: AggregateType,
    ) -> Word {
        let is_by_value = self
            .current_function
            .as_ref()
            .is_some_and(|f| arg_index < f.in_arguments.len());
        let val = if is_by_value {
            self.get_argument_pointer(arg_index)
        } else {
            let ptr = self.get_argument_pointer(arg_index);
            let load_type = self.get_type(src_type, 1);
            self.module.load(load_type, ptr, None).expect("load")
        };
        self.bitcast_if_needed(dst_type, src_type, val)
    }

    // -- Type helpers ------------------------------------------------------

    /// SPIR-V signed 32-bit integer type.
    pub fn type_s32(&mut self) -> Word {
        self.module.type_int(32, 1)
    }

    /// SPIR-V unsigned 32-bit integer type.
    pub fn type_u32(&mut self) -> Word {
        self.module.type_int(32, 0)
    }

    /// SPIR-V 32-bit floating-point type.
    pub fn type_fp32(&mut self) -> Word {
        self.module.type_float(32)
    }

    /// SPIR-V 64-bit floating-point type.
    pub fn type_fp64(&mut self) -> Word {
        self.module.type_float(64)
    }

    /// Get the SPIR-V type for an aggregate type, handling arrays and vectors.
    pub fn get_type(&mut self, agg_type: AggregateType, length: i32) -> Word {
        if agg_type.contains(AggregateType::ARRAY) {
            let inner = agg_type & !AggregateType::ARRAY;
            let element_type = self.get_type(inner, 1);
            if length > 0 {
                let u32_ty = self.type_u32();
                #[allow(clippy::cast_sign_loss)]
                let len_const = self.module.constant_bit32(u32_ty, length as u32);
                self.module.type_array(element_type, len_const)
            } else {
                self.module.type_runtime_array(element_type)
            }
        } else if (agg_type & AggregateType::ELEMENT_COUNT_MASK) != AggregateType::empty() {
            let vector_len = match agg_type & AggregateType::ELEMENT_COUNT_MASK {
                AggregateType::VECTOR2 => 2,
                AggregateType::VECTOR3 => 3,
                AggregateType::VECTOR4 => 4,
                _ => 1,
            };
            let scalar = agg_type & !AggregateType::ELEMENT_COUNT_MASK;
            let scalar_type = self.get_type(scalar, 1);
            self.module.type_vector(scalar_type, vector_len)
        } else {
            let elem = agg_type & AggregateType::ELEMENT_TYPE_MASK;
            match elem {
                AggregateType::VOID => self.module.type_void(),
                AggregateType::BOOL => self.module.type_bool(),
                AggregateType::FP32 => self.type_fp32(),
                AggregateType::FP64 => self.type_fp64(),
                AggregateType::S32 => self.type_s32(),
                AggregateType::U32 => self.type_u32(),
                _ => panic!("invalid aggregate type {agg_type:?}"),
            }
        }
    }

    // -- Bitcast -----------------------------------------------------------

    /// Bitcast a value between types if they differ.
    pub fn bitcast_if_needed(
        &mut self,
        dst_type: AggregateType,
        src_type: AggregateType,
        value: Word,
    ) -> Word {
        if dst_type == src_type {
            return value;
        }

        let dst_elem = dst_type & AggregateType::ELEMENT_TYPE_MASK;
        let src_elem = src_type & AggregateType::ELEMENT_TYPE_MASK;

        if dst_elem == AggregateType::BOOL {
            // Convert to bool: compare != 0
            let s32_val = self.bitcast_if_needed(AggregateType::S32, src_type, value);
            let s32_ty = self.type_s32();
            let zero = self.module.constant_bit32(s32_ty, 0);
            let bool_ty = self.module.type_bool();
            self.module
                .i_not_equal(bool_ty, s32_val, zero)
                .expect("i_not_equal")
        } else if src_elem == AggregateType::BOOL {
            // Convert from bool: select true/false
            let s32_ty = self.type_s32();
            let int_true = self.module.constant_bit32(s32_ty, u32::MAX); // IrConsts.True = -1
            let int_false = self.module.constant_bit32(s32_ty, 0);
            let selected = self
                .module
                .select(s32_ty, value, int_true, int_false)
                .expect("select");
            self.bitcast_if_needed(dst_type, AggregateType::S32, selected)
        } else {
            debug_assert_eq!(
                dst_type.size_in_bytes(),
                src_type.size_in_bytes(),
                "SPIR-V OpBitcast requires matching bit widths (dst={dst_type:?}, src={src_type:?})",
            );
            let dst_spv_ty = self.get_type(dst_type, 1);
            self.module.bitcast(dst_spv_ty, value).expect("bitcast")
        }
    }

    // -- Convenience: Get typed values -------------------------------------

    /// Get a value as FP32.
    pub fn get_fp32(&mut self, node: NodeId) -> Word {
        self.get(AggregateType::FP32, node)
    }

    /// Get a value as FP64.
    pub fn get_fp64(&mut self, node: NodeId) -> Word {
        self.get(AggregateType::FP64, node)
    }

    /// Get a value as S32.
    pub fn get_s32(&mut self, node: NodeId) -> Word {
        self.get(AggregateType::S32, node)
    }

    /// Get a value as U32.
    pub fn get_u32(&mut self, node: NodeId) -> Word {
        self.get(AggregateType::U32, node)
    }

    // -- Helpers for checking last instruction ------------------------------

    /// Check if a block's last child is a control-flow terminator.
    #[must_use]
    pub fn is_last_cf(&self, block: NodeId) -> bool {
        let children = self.arena.block_children(block);
        if let Some(&last) = children.last() {
            if let AstNodeData::Operation { inst, .. } = self.arena.get(last) {
                let op = inst.opcode();
                return op == Instruction::DISCARD.bits()
                    || op == Instruction::LOOP_BREAK.bits()
                    || op == Instruction::LOOP_CONTINUE.bits()
                    || op == Instruction::RETURN.bits();
            }
        }
        false
    }

    /// Check if a block has a sibling that is an `Else` or `ElseIf`.
    #[must_use]
    pub fn has_else_sibling(&self, block: NodeId) -> bool {
        // Check if the next sibling is Else or ElseIf
        if let Some(parent) = self.arena.parent(block) {
            let siblings = self.arena.block_children(parent);
            let mut found_self = false;
            for &sib in &siblings {
                if sib == block {
                    found_self = true;
                    continue;
                }
                if found_self {
                    if self.arena.is_block(sib) {
                        let bt = self.arena.block_type(sib);
                        return matches!(bt, AstBlockType::Else | AstBlockType::ElseIf);
                    }
                    return false;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::ShaderStage;

    #[test]
    fn type_helpers_return_unique_ids() {
        let info = StructuredProgramInfo::new();
        let arena = AstArena::new();
        let usage = AttributeUsage::new();
        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let host = HostCapabilities::default();
        let props = crate::structured_ir::shader_properties::ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let mut ctx = CodeGenContext::new(&info, &arena, &params);

        let s32 = ctx.type_s32();
        let u32_t = ctx.type_u32();
        let fp32 = ctx.type_fp32();
        let fp64 = ctx.type_fp64();

        // Types should be distinct
        assert_ne!(s32, fp32);
        assert_ne!(s32, fp64);
        assert_ne!(fp32, fp64);
        // s32 and u32 may or may not be same depending on rspirv dedup
        let _ = u32_t;
    }

    #[test]
    fn get_type_vector() {
        let info = StructuredProgramInfo::new();
        let arena = AstArena::new();
        let usage = AttributeUsage::new();
        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let host = HostCapabilities::default();
        let props = crate::structured_ir::shader_properties::ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let mut ctx = CodeGenContext::new(&info, &arena, &params);

        let vec4_fp32 = ctx.get_type(AggregateType::VECTOR4 | AggregateType::FP32, 1);
        assert_ne!(vec4_fp32, 0);
    }

    #[test]
    fn bitcast_same_type_is_identity() {
        let info = StructuredProgramInfo::new();
        let arena = AstArena::new();
        let usage = AttributeUsage::new();
        let defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let host = HostCapabilities::default();
        let props = crate::structured_ir::shader_properties::ShaderProperties::new();
        let params = CodeGenParameters {
            attribute_usage: &usage,
            definitions: &defs,
            properties: &props,
            host_capabilities: &host,
            target_api: TargetApi::Vulkan,
        };
        let mut ctx = CodeGenContext::new(&info, &arena, &params);

        // Same type returns the same value ID
        let result = ctx.bitcast_if_needed(AggregateType::S32, AggregateType::S32, 42);
        assert_eq!(result, 42);
    }
}
