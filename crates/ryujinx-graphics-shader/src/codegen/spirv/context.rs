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
use crate::ir::{Instruction, OperandType};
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

use super::bda::{self, BdaGlobalKind, BdaHelper, BdaPage};
use super::types::{ImageDeclaration, SamplerDeclaration};

// -----------------------------------------------------------------------
// Block label state
// -----------------------------------------------------------------------

/// Returns `true` if any function in `info` executes global/SSBO/image atomics,
/// sub-word BDA CAS stores, or memory barriers.
fn scan_uses_atomics_or_membar(info: &StructuredProgramInfo, arena: &AstArena) -> bool {
    let mut stack: Vec<NodeId> = Vec::new();
    for func in &info.functions {
        if func.name.starts_with("BdaGlobalAtomic")
            || func.name == "BdaGlobalStore8"
            || func.name == "BdaGlobalStore16"
        {
            return true;
        }
        stack.push(func.main_block);
        while let Some(node) = stack.pop() {
            match arena.get(node) {
                AstNodeData::Block { condition, .. } => {
                    if let Some(cond) = *condition {
                        stack.push(cond);
                    }
                    stack.extend(arena.block_children(node));
                }
                AstNodeData::Assignment { source, .. } => {
                    stack.push(*source);
                }
                AstNodeData::Operation {
                    inst,
                    sources,
                    sources_count,
                    ..
                }
                | AstNodeData::TextureOperation {
                    inst,
                    sources,
                    sources_count,
                    ..
                } => {
                    let opc = inst.opcode();
                    if inst.is_atomic()
                        || opc == Instruction::IMAGE_ATOMIC.opcode()
                        || opc == Instruction::MEMORY_BARRIER.opcode()
                        || opc == Instruction::GROUP_MEMORY_BARRIER.opcode()
                    {
                        return true;
                    }
                    let limit = (*sources_count).min(sources.len());
                    stack.extend_from_slice(&sources[..limit]);
                }
                _ => {}
            }
        }
    }
    false
}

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

/// Cache key `(sources_count, c0, c1, c2, c3)` for constant-index UBO loads.
pub type CbLoadKey = (u8, i32, i32, i32, i32);

/// Cache key `(set_binding, opt_index_word, opt_lod_word)` for coalesced
/// `OpImageQuerySize` / `OpImageQuerySizeLod` results within a dominating scope.
pub type TexSizeCacheKey = (SetBindingPair, Option<Word>, Option<Word>);

/// Proven finiteness guarantee for an FP32 SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatRange {
    /// Provably finite (never NaN or ±Inf), but magnitude may approach `f32::MAX`.
    Finite,
    /// Provably finite with `|x| <= 2^32`, so a single `+`, `-`, `*`, or `fma`
    /// of bounded operands cannot overflow to ±Inf or produce NaN.
    Bounded,
}

impl FloatRange {
    /// Combines two range guarantees by taking the weaker (more conservative) one.
    #[must_use]
    pub const fn min(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bounded, Self::Bounded) => Self::Bounded,
            _ => Self::Finite,
        }
    }
}

/// Single block-scoped map of constant-index UBO loads.
type CbLoadScope = HashMap<CbLoadKey, (Word, AggregateType)>;

/// Central context for SPIR-V code generation.
///
/// Owns the SPIR-V module and all declaration lookup tables.
#[allow(clippy::struct_excessive_bools)]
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
    /// Recorded SPIR-V SSA `(value, native_type)` for each SSA-promoted local
    /// once its single assignment executes (avoids premature `OpBitcast` churn).
    ssa_local_values: HashMap<NodeId, (Word, AggregateType)>,
    /// Tracks the pre-bitcast `(origin_type, origin_word)` for emitted `OpBitcast`
    /// results so round-trip (`S32 -> U32 -> S32`) and chained bitcasts collapse.
    bitcast_origins: HashMap<Word, (AggregateType, Word)>,
    /// Tracks `OpLogicalNot` input -> result origins so double negation `!!x -> x` collapses.
    logical_not_origins: HashMap<Word, Word>,
    /// Block-scoped cache of constant-index `ConstantBuffer` loads `(len, c0, c1, c2, c3) -> (word, type)`.
    /// Every entry is guaranteed to strictly dominate all uses in the active and nested scopes.
    cb_load_scopes: Vec<CbLoadScope>,
    /// Block-scoped cache of `(origin_word, target_type) -> bitcast_word`.
    bitcast_scopes: Vec<HashMap<(Word, AggregateType), Word>>,
    /// Block-scoped cache of coalesced `OpImageQuerySize`/`OpImageQuerySizeLod` results.
    tex_size_scopes: Vec<HashMap<TexSizeCacheKey, Word>>,
    /// SSA locals that hold the same value in every invocation of the draw or
    /// dispatch (only tracked when `tracks_uniform_locals` is set).
    uniform_ssa_locals: HashSet<NodeId>,
    /// Single-def SSA locals whose 32-bit float value is provably finite.
    finite_fp32_ssa_locals: HashMap<NodeId, FloatRange>,
    /// `OpIAdd` result -> `(base, constant offset)`, used to spot global memory
    /// addresses that are likely to share a guest page.
    address_offsets: HashMap<Word, (Word, i32)>,
    /// Bases of a non-constant sum -> `(result, constant offset)` of its first
    /// occurrence, so repeated `reg + ureg` address math maps to one base.
    address_sums: HashMap<(Word, Word), (Word, i32)>,
    /// Block-scoped guest pages already walked, keyed by address base.
    bda_page_scopes: Vec<Vec<(Word, BdaPage)>>,
    /// Per-function SSA `u64` host address of the BDA level-1 page table.
    pub bda_l1_ptr: Option<Word>,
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
    /// `*ArrayDynamicIndexing` capabilities already added to this module.
    pub dynamic_indexing_caps: Vec<spv_generator::spirv::Capability>,
    /// On-demand capabilities already emitted via [`Self::require_capability`].
    emitted_capabilities: Vec<spv_generator::spirv::Capability>,
    /// Whether the shader indexes descriptor arrays, making it worthwhile to
    /// track which SSA locals are dynamically uniform.
    pub tracks_uniform_locals: bool,
    /// Whether the shader writes memory that a storage-buffer load may alias.
    pub writes_buffers: bool,
    /// Storage buffer bindings written (`STORE` or atomic) in the shader AST.
    pub written_storage_buffers: HashSet<i32>,
    /// Conservatively set if a storage-buffer write had a non-constant binding.
    pub all_storage_buffers_written: bool,
    /// Whether the shader writes or executes atomics through BDA global memory.
    pub uses_global_bda_write: bool,
    /// Storage image `(set, binding)` pairs written (`IMAGE_STORE` or `IMAGE_ATOMIC`).
    pub written_images: HashSet<SetBindingPair>,
    /// Storage image `(set, binding)` pairs read (`IMAGE_LOAD` or `IMAGE_ATOMIC`).
    pub read_images: HashSet<SetBindingPair>,
    /// Whether the shader emits fragment shader interlock instructions.
    pub uses_interlock: bool,
    /// Whether the shader demotes fragments to helper invocations.
    pub uses_demote: bool,
    /// Whether the shader accesses global memory through the BDA page table.
    pub uses_global_bda: bool,
    /// Global memory helper functions requested so far and their SPIR-V ids.
    pub bda_helpers: Vec<(BdaHelper, Word)>,
    /// Calls of [`BdaHelper::Walk`] emitted so far in the whole module.
    pub bda_walk_calls: u32,
    /// Calls of [`BdaHelper::Access`] emitted so far, without sub-word stores.
    pub bda_access_calls: u32,
    /// Calls of [`BdaHelper::DirectAccess`] emitted so far, without sub-word stores.
    pub bda_direct_access_calls: u32,
    /// Sub-word stores emitted so far, through either access helper.
    pub bda_subword_store_calls: u32,
    /// Whether the shader executes any global/SSBO/image atomic, sub-word BDA
    /// CAS store, or memory barrier, requiring `Coherent` on written SSBOs and
    /// BDA memory structs so pre-Volta L1 caches never serve stale values in
    /// guest spin-waits.
    pub uses_atomics_or_membar: bool,
    /// Lazily-declared `Block` struct holding a single `u32`, shared by the BDA
    /// and spilled shared-memory pointer types.
    word_block_struct: Option<Word>,
    /// Whether `word_block_struct` member 0 has already been decorated `Coherent`.
    word_block_coherent: bool,
    /// Lazily-declared `(u64_block_ptr, u64_field_ptr, u32_block_ptr, u32_field_ptr)`
    /// `PhysicalStorageBuffer` pointer types for BDA page-table global memory helpers.
    pub bda_pointer_types: Option<(Word, Word, Word, Word)>,
    /// Lazily-declared `(words, block_ptr, field_ptr)` `PhysicalStorageBuffer` pointer
    /// types for `uvec2` and `uvec4` global memory accesses.
    bda_vector_pointer_types: Vec<(u32, Word, Word)>,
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
        let uses_atomics_or_membar = scan_uses_atomics_or_membar(info, arena);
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
            bitcast_origins: HashMap::new(),
            logical_not_origins: HashMap::new(),
            cb_load_scopes: Vec::new(),
            bitcast_scopes: Vec::new(),
            tex_size_scopes: Vec::new(),
            uniform_ssa_locals: HashSet::new(),
            finite_fp32_ssa_locals: HashMap::new(),
            address_offsets: HashMap::new(),
            address_sums: HashMap::new(),
            bda_page_scopes: Vec::new(),
            bda_l1_ptr: None,
            func_args: HashMap::new(),
            functions: HashMap::new(),
            block_labels: HashMap::new(),
            loop_targets: HashMap::new(),
            current_block: None,
            is_main_function: false,
            may_have_returned: false,
            uniform_barriers: std::collections::HashSet::new(),
            was_non_uniform_access_declared: false,
            dynamic_indexing_caps: Vec::new(),
            emitted_capabilities: Vec::new(),
            tracks_uniform_locals: false,
            writes_buffers: false,
            written_storage_buffers: HashSet::new(),
            all_storage_buffers_written: false,
            uses_global_bda_write: false,
            written_images: HashSet::new(),
            read_images: HashSet::new(),
            uses_interlock: false,
            uses_demote: false,
            uses_global_bda: false,
            bda_helpers: Vec::new(),
            bda_walk_calls: 0,
            bda_access_calls: 0,
            bda_direct_access_calls: 0,
            bda_subword_store_calls: 0,
            uses_atomics_or_membar,
            word_block_struct: None,
            word_block_coherent: false,
            bda_pointer_types: None,
            bda_vector_pointer_types: Vec::new(),
            smem_bda_pointer_types: None,
            hmma_batch_scratch: None,
            shared_mem_bda_layout: HashMap::new(),
            shared_mem_bda_stride_bytes: 0,
            current_shared_mem_bda_base: None,
        }
    }

    /// Lazily creates the `Block`-decorated `struct { u32 }`.
    ///
    /// `rspirv` deduplicates identical structs, so decorating it once per user
    /// would repeat `Offset` on the same member, which is invalid SPIR-V.
    fn ensure_word_block_struct(&mut self) -> Word {
        if let Some(ty) = self.word_block_struct {
            return ty;
        }
        let u32_ty = self.type_u32();
        let ty = self.module.type_struct([u32_ty]);
        self.module
            .decorate(ty, spv_generator::spirv::Decoration::Block, []);
        self.module.member_decorate(
            ty,
            0,
            spv_generator::spirv::Decoration::Offset,
            [spv_generator::Operand::LiteralBit32(0)],
        );
        self.word_block_struct = Some(ty);
        ty
    }

    /// Decorates `word_block_struct` member 0 with `Decoration::Coherent` at most
    /// once across both global BDA and spilled shared-memory BDA pointer users.
    fn ensure_word_block_coherent(&mut self, u32_struct: Word) {
        if self.word_block_coherent {
            return;
        }
        self.module.member_decorate(
            u32_struct,
            0,
            spv_generator::spirv::Decoration::Coherent,
            [],
        );
        self.word_block_coherent = true;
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
        let u32_struct = self.ensure_word_block_struct();
        if self.uses_atomics_or_membar {
            self.ensure_word_block_coherent(u32_struct);
        }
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

    /// Lazily creates and caches the `Block`-decorated `PhysicalStorageBuffer`
    /// pointer types `(block_ptr, field_ptr)` for a vector of `words` `u32`s.
    pub fn ensure_bda_vector_pointer_types(&mut self, words: u32) -> (Word, Word) {
        if let Some(&(_, block_ptr, field_ptr)) = self
            .bda_vector_pointer_types
            .iter()
            .find(|types| types.0 == words)
        {
            return (block_ptr, field_ptr);
        }
        let u32_ty = self.type_u32();
        let vec_ty = self.module.type_vector(u32_ty, words);
        // Ids only grow, so a smaller one is the identical struct of a constant buffer
        // with a single `uvec4`, which already carries the same decorations.
        let first_new_id = self.module.id();
        let vec_struct = self.module.type_struct([vec_ty]);
        if vec_struct > first_new_id {
            self.module
                .decorate(vec_struct, spv_generator::spirv::Decoration::Block, []);
            self.module.member_decorate(
                vec_struct,
                0,
                spv_generator::spirv::Decoration::Offset,
                [spv_generator::Operand::LiteralBit32(0)],
            );
            if self.uses_atomics_or_membar {
                self.module.member_decorate(
                    vec_struct,
                    0,
                    spv_generator::spirv::Decoration::Coherent,
                    [],
                );
            }
        }
        let block_ptr = self.module.type_pointer(
            None,
            spv_generator::spirv::StorageClass::PhysicalStorageBuffer,
            vec_struct,
        );
        let field_ptr = self.module.type_pointer(
            None,
            spv_generator::spirv::StorageClass::PhysicalStorageBuffer,
            vec_ty,
        );
        self.bda_vector_pointer_types
            .push((words, block_ptr, field_ptr));
        (block_ptr, field_ptr)
    }

    /// Lazily creates and caches `Coherent` `Block`-decorated `PhysicalStorageBuffer`
    /// pointer types `(u32_block_ptr, u32_field_ptr)` for spilled compute shared memory.
    pub fn ensure_smem_bda_pointer_types(&mut self) -> (Word, Word) {
        if let Some(types) = self.smem_bda_pointer_types {
            return types;
        }
        let u32_ty = self.type_u32();
        let u32_struct = self.ensure_word_block_struct();
        self.ensure_word_block_coherent(u32_struct);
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
        self.bitcast_origins.clear();
        self.logical_not_origins.clear();
        self.cb_load_scopes.clear();
        self.bitcast_scopes.clear();
        self.tex_size_scopes.clear();
        self.uniform_ssa_locals.clear();
        self.finite_fp32_ssa_locals.clear();
        self.address_offsets.clear();
        self.address_sums.clear();
        self.bda_page_scopes.clear();
        self.bda_l1_ptr = None;
        self.func_args.clear();
    }

    /// Push a new dominating value-reuse scope for an AST block.
    ///
    /// The outermost scope opens in the function's entry block, which makes it the
    /// place to load what every global memory access of the function needs.
    pub fn push_value_scope(&mut self) {
        let is_function_entry = self.bda_page_scopes.is_empty();
        self.cb_load_scopes.push(HashMap::new());
        self.bitcast_scopes.push(HashMap::new());
        self.tex_size_scopes.push(HashMap::new());
        self.bda_page_scopes.push(Vec::new());
        if is_function_entry && self.uses_global_bda {
            let main_block = self.current_function.as_ref().map(|f| f.main_block);
            if main_block.is_some_and(|block| self.calls_global_bda(block)) {
                self.get_or_load_bda_l1();
            }
        }
    }

    /// Pop the current dominating value-reuse scope upon leaving an AST block.
    pub fn pop_value_scope(&mut self) {
        self.cb_load_scopes.pop();
        self.bitcast_scopes.pop();
        self.tex_size_scopes.pop();
        self.bda_page_scopes.pop();
    }

    /// Emit a SPIR-V capability at most once in the module header.
    pub fn require_capability(&mut self, cap: spv_generator::spirv::Capability) {
        if !self.emitted_capabilities.contains(&cap) {
            self.emitted_capabilities.push(cap);
            self.module.add_capability(cap);
        }
    }

    /// Look up a cached dominating `OpImageQuerySize`/`OpImageQuerySizeLod` result.
    #[must_use]
    pub fn get_cached_tex_size(&self, key: TexSizeCacheKey) -> Option<Word> {
        for scope in self.tex_size_scopes.iter().rev() {
            if let Some(&val) = scope.get(&key) {
                return Some(val);
            }
        }
        None
    }

    /// Cache an `OpImageQuerySize`/`OpImageQuerySizeLod` result in the current scope.
    pub fn cache_tex_size(&mut self, key: TexSizeCacheKey, value: Word) {
        if let Some(scope) = self.tex_size_scopes.last_mut() {
            scope.insert(key, value);
        }
    }

    /// Record that SSA local `local_id` holds a provably finite FP32 value.
    pub fn mark_finite_fp32_ssa_local(&mut self, local_id: NodeId, range: FloatRange) {
        self.finite_fp32_ssa_locals.insert(local_id, range);
    }

    /// Returns the proven FP32 finiteness guarantee for SSA local `local_id`, if any.
    #[must_use]
    pub fn get_finite_fp32_ssa_local(&self, local_id: NodeId) -> Option<FloatRange> {
        self.finite_fp32_ssa_locals.get(&local_id).copied()
    }

    /// Look up a cached constant-index constant-buffer load in the dominating scope chain.
    #[must_use]
    pub fn get_cached_cb_load(&self, key: CbLoadKey) -> Option<(Word, AggregateType)> {
        for scope in self.cb_load_scopes.iter().rev() {
            if let Some(&val) = scope.get(&key) {
                return Some(val);
            }
        }
        None
    }

    /// Cache a constant-index constant-buffer load in the current dominating scope.
    pub fn cache_cb_load(&mut self, key: CbLoadKey, value: Word, var_type: AggregateType) {
        if let Some(scope) = self.cb_load_scopes.last_mut() {
            scope.insert(key, (value, var_type));
        }
    }

    /// Record `result = lhs + rhs`; each operand carries its value when constant.
    pub fn record_int_add(
        &mut self,
        result: Word,
        lhs: (Word, Option<i32>),
        rhs: (Word, Option<i32>),
    ) {
        let origin = match (lhs, rhs) {
            ((value, None), (_, Some(imm))) | ((_, Some(imm)), (value, None)) => {
                let (base, offset) = self.resolve_address_offset(value);
                (base, offset.wrapping_add(imm))
            }
            ((a, None), (b, None)) => {
                let (base_a, offset_a) = self.resolve_address_offset(a);
                let (base_b, offset_b) = self.resolve_address_offset(b);
                let offset = offset_a.wrapping_add(offset_b);
                let key = (base_a.min(base_b), base_a.max(base_b));
                let (base, base_offset) = *self.address_sums.entry(key).or_insert((result, offset));
                (base, offset.wrapping_sub(base_offset))
            }
            ((_, Some(_)), (_, Some(_))) => return,
        };
        self.address_offsets.insert(result, origin);
    }

    /// Split `value` into the `(base, constant offset)` it was computed from,
    /// looking through bitcasts.
    #[must_use]
    pub fn resolve_address_offset(&self, value: Word) -> (Word, i32) {
        let value = self
            .bitcast_origins
            .get(&value)
            .map_or(value, |&(_, origin)| origin);
        self.address_offsets
            .get(&value)
            .copied()
            .unwrap_or((value, 0))
    }

    /// Look up a dominating page walk of the address `(base + offset, addr_hi)`, or
    /// failing that, one whose address is less than one page away.
    #[must_use]
    pub fn get_cached_bda_page(&self, base: Word, offset: i32, addr_hi: Word) -> Option<BdaPage> {
        let pages = || {
            self.bda_page_scopes
                .iter()
                .rev()
                .flat_map(|scope| scope.iter().rev())
                .filter(|(page_base, _)| *page_base == base)
                .map(|&(_, page)| page)
        };
        pages()
            .find(|page| page.offset == offset && page.addr_hi == addr_hi)
            .or_else(|| {
                pages()
                    .find(|page| page.offset.wrapping_sub(offset).unsigned_abs() < bda::PAGE_SIZE)
            })
    }

    /// Cache a page walk in the current dominating scope.
    pub fn cache_bda_page(&mut self, base: Word, page: BdaPage) {
        if let Some(scope) = self.bda_page_scopes.last_mut() {
            scope.push((base, page));
        }
    }

    /// Get the host address of the BDA level-1 page table, loading it on first use.
    ///
    /// Functions with global memory accesses do so on entry, see
    /// [`Self::push_value_scope`].
    pub fn get_or_load_bda_l1(&mut self) -> Word {
        if let Some(l1_bda) = self.bda_l1_ptr {
            return l1_bda;
        }
        let l1_bda = bda::load_l1_table(self);
        // A load in a nested block does not dominate the rest of the function.
        if self.bda_page_scopes.len() <= 1 {
            self.bda_l1_ptr = Some(l1_bda);
        }
        l1_bda
    }

    /// Whether the AST below `node` calls a `BdaGlobal*` helper.
    fn calls_global_bda(&self, node: NodeId) -> bool {
        if node == NodeId::INVALID {
            return false;
        }
        match self.arena.get(node) {
            AstNodeData::Block { condition, .. } => {
                condition.is_some_and(|c| self.calls_global_bda(c))
                    || self
                        .arena
                        .iter_block_children(node)
                        .any(|child| self.calls_global_bda(child))
            }
            AstNodeData::Assignment { source, .. } => self.calls_global_bda(*source),
            AstNodeData::Operation {
                inst,
                sources,
                sources_count,
                ..
            } => {
                (inst.opcode() == Instruction::CALL.opcode()
                    && sources
                        .first()
                        .is_some_and(|&callee| self.is_global_bda_function(callee)))
                    || sources
                        .iter()
                        .take(*sources_count)
                        .any(|&source| self.calls_global_bda(source))
            }
            AstNodeData::TextureOperation {
                sources,
                sources_count,
                ..
            } => sources
                .iter()
                .take(*sources_count)
                .any(|&source| self.calls_global_bda(source)),
            _ => false,
        }
    }

    /// Whether `callee`, the first source of a `CALL`, names a `BdaGlobal*` helper.
    fn is_global_bda_function(&self, callee: NodeId) -> bool {
        let AstNodeData::Operand(operand) = self.arena.get(callee) else {
            return false;
        };
        operand.op_type == OperandType::Constant
            && usize::try_from(operand.value)
                .ok()
                .and_then(|index| self.functions.get(&index))
                .is_some_and(|(function, _)| BdaGlobalKind::from_name(&function.name).is_some())
    }

    /// Get the SPIR-V id of a global memory helper, requesting its body on first use.
    pub fn bda_helper(&mut self, helper: BdaHelper) -> Word {
        if let Some(&(_, id)) = self.bda_helpers.iter().find(|(h, _)| *h == helper) {
            return id;
        }
        let id = self.module.id();
        self.bda_helpers.push((helper, id));
        id
    }

    /// Emit `OpLogicalNot`, collapsing double negation `!!x -> x`.
    pub fn emit_logical_not(&mut self, value: Word) -> Word {
        if let Some(&orig) = self.logical_not_origins.get(&value) {
            return orig;
        }
        let bool_ty = self.module.type_bool();
        let res = self
            .module
            .logical_not(bool_ty, value)
            .expect("logical_not");
        self.logical_not_origins.insert(res, value);
        res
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

    /// Record the SPIR-V SSA `(value, native_type)` produced by `local_id`'s single assignment.
    pub fn set_ssa_local_value(
        &mut self,
        local_id: NodeId,
        spv_val: Word,
        native_type: AggregateType,
    ) {
        self.ssa_local_values
            .insert(local_id, (spv_val, native_type));
    }

    /// Retrieve the raw `(value, native_type)` of an already-emitted SSA local.
    #[must_use]
    pub fn get_ssa_local_raw(&self, local_id: NodeId) -> Option<(Word, AggregateType)> {
        self.ssa_local_values.get(&local_id).copied()
    }

    /// Record that SSA local `local_id` is dynamically uniform.
    pub fn mark_uniform_ssa_local(&mut self, local_id: NodeId) {
        self.uniform_ssa_locals.insert(local_id);
    }

    /// Returns whether `local_id` was recorded as dynamically uniform.
    #[must_use]
    pub fn is_uniform_ssa_local(&self, local_id: NodeId) -> bool {
        self.uniform_ssa_locals.contains(&local_id)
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
        interface.sort_unstable();
        interface
    }

    // -- Value retrieval ---------------------------------------------------

    /// Get a SPIR-V value from an AST node, bitcasting to the requested type.
    pub fn get(&mut self, req_type: AggregateType, node: NodeId) -> Word {
        enum Kind {
            Op,
            Operand(crate::ir::OperandType, i32, AggregateType),
        }
        let kind = match self.arena.get(node) {
            AstNodeData::Operation { .. } | AstNodeData::TextureOperation { .. } => Kind::Op,
            AstNodeData::Operand(op_data) => {
                Kind::Operand(op_data.op_type, op_data.value, op_data.var_type)
            }
            other => panic!("unexpected AST node type for Get(): {other:?}"),
        };
        match kind {
            Kind::Op => {
                let result = super::instructions::generate(self, node);
                self.bitcast_if_needed(req_type, result.result_type, result.value.unwrap_or(0))
            }
            Kind::Operand(op_type, value, var_type) => match op_type {
                crate::ir::OperandType::Argument => {
                    self.get_argument(req_type, value as usize, var_type)
                }
                crate::ir::OperandType::Constant => self.get_constant(req_type, value),
                crate::ir::OperandType::LocalVariable => self.get_local(req_type, node, var_type),
                crate::ir::OperandType::Undefined => self.get_undefined(req_type),
                _ => panic!("invalid operand type {op_type:?}"),
            },
        }
    }

    /// Get a value and also return its type.
    pub fn get_with_type(&mut self, node: NodeId) -> (Word, AggregateType) {
        enum Kind {
            Op,
            Local(AggregateType),
        }
        let kind = match self.arena.get(node) {
            AstNodeData::Operation { .. } | AstNodeData::TextureOperation { .. } => Kind::Op,
            AstNodeData::Operand(op_data)
                if op_data.op_type == crate::ir::OperandType::LocalVariable =>
            {
                Kind::Local(op_data.var_type)
            }
            _ => panic!("unexpected AST node for GetWithType"),
        };
        match kind {
            Kind::Op => {
                let result = super::instructions::generate(self, node);
                (result.value.unwrap_or(0), result.result_type)
            }
            Kind::Local(var_type) => {
                if let Some((val, actual_ty)) = self.ssa_local_values.get(&node).copied() {
                    (val, actual_ty)
                } else {
                    let val = self.get_local(var_type, node, var_type);
                    (val, var_type)
                }
            }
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
        if let Some((val, actual_ty)) = self.ssa_local_values.get(&local_id).copied() {
            return self.bitcast_if_needed(dst_type, actual_ty, val);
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
        self.require_capability(spv_generator::spirv::Capability::Float64);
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
            // Strip chained / round-trip `OpBitcast` (e.g., S32 -> U32 -> S32
            // or U32 -> FP32 -> S32) back to the original dominating value.
            let (orig_type, orig_val) = self
                .bitcast_origins
                .get(&value)
                .copied()
                .unwrap_or((src_type, value));
            if orig_type == dst_type {
                return orig_val;
            }
            for scope in self.bitcast_scopes.iter().rev() {
                if let Some(&cached) = scope.get(&(orig_val, dst_type)) {
                    return cached;
                }
            }
            debug_assert_eq!(
                dst_type.size_in_bytes(),
                orig_type.size_in_bytes(),
                "SPIR-V OpBitcast requires matching bit widths (dst={dst_type:?}, src={orig_type:?})",
            );
            let dst_spv_ty = self.get_type(dst_type, 1);
            let res = self.module.bitcast(dst_spv_ty, orig_val).expect("bitcast");
            self.bitcast_origins.insert(res, (orig_type, orig_val));
            if let Some(scope) = self.bitcast_scopes.last_mut() {
                scope.insert((orig_val, dst_type), res);
            }
            res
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
        if let Some(last) = self.arena.block_last_child(block) {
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
        if let Some(sib) = self.arena.next_sibling(block) {
            if self.arena.is_block(sib) {
                let bt = self.arena.block_type(sib);
                return matches!(bt, AstBlockType::Else | AstBlockType::ElseIf);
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

    #[test]
    fn bitcast_roundtrip_and_scoped_dedup_eliminate_redundant_casts() {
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
        let void_ty = ctx.module.type_void();
        let fn_ty = ctx.module.type_function(void_ty, []);
        let _f = ctx
            .module
            .begin_function(
                void_ty,
                None,
                spv_generator::spirv::FunctionControl::NONE,
                fn_ty,
            )
            .unwrap();
        let _lbl = ctx.module.begin_block(None).unwrap();
        ctx.push_value_scope();

        let s32_ty = ctx.type_s32();
        let orig = ctx.module.constant_bit32(s32_ty, 7);
        let as_u32 = ctx.bitcast_if_needed(AggregateType::U32, AggregateType::S32, orig);
        let as_u32_again = ctx.bitcast_if_needed(AggregateType::U32, AggregateType::S32, orig);
        assert_eq!(as_u32, as_u32_again);
        let roundtrip = ctx.bitcast_if_needed(AggregateType::S32, AggregateType::U32, as_u32);
        assert_eq!(roundtrip, orig);

        let b_ty = ctx.module.type_bool();
        let b = ctx.module.constant_true(b_ty);
        let nb = ctx.emit_logical_not(b);
        let nnb = ctx.emit_logical_not(nb);
        assert_eq!(nnb, b);

        ctx.pop_value_scope();
        ctx.module.ret().unwrap();
        ctx.module.end_function().unwrap();
    }
}
