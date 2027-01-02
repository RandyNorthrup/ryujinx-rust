// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SPIR-V module builder wrapping [`rspirv::dr::Builder`].
//!
//! Provides a builder API that mirrors the C# `Spv.Generator.Module` class,
//! delegating to `rspirv` for instruction encoding and binary serialization.

use rspirv::dr;
use rspirv::dr::Operand;
use spirv::Word;
use std::collections::HashMap;

use crate::glsl_std_450::GlslOp;

// ---------------------------------------------------------------------------
// Constant deduplication helpers
// ---------------------------------------------------------------------------

macro_rules! dedup_const {
    ($self:expr, $op:expr, $rt:expr, $ops:expr, $create:expr) => {{
        let key = ConstantKey {
            opcode: $op,
            result_type: $rt,
            operands: $ops,
        };
        if let Some(&id) = $self.constants.get(&key) {
            id
        } else {
            let id = $create;
            $self.constants.insert(key, id);
            id
        }
    }};
}

// ---------------------------------------------------------------------------
// Constant deduplication key
// ---------------------------------------------------------------------------

/// Key for deduplicating constant instructions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ConstantKey {
    opcode: spirv::Op,
    result_type: Option<Word>,
    operands: Vec<Operand>,
}

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

/// SPIR-V module builder.
///
/// Wraps [`rspirv::dr::Builder`] with a higher-level API matching the C#
/// `Spv.Generator.Module` interface.  Type declarations are automatically
/// deduplicated by `rspirv`; constants are deduplicated by this wrapper.
pub struct Module {
    builder: dr::Builder,
    glsl_ext_id: Option<Word>,
    /// O(1) caches for SPIR-V types (avoids `rspirv::dr::Builder`'s O(N) linear
    /// scan over `types_global_values` on every `type_*` lookup).
    void_ty: Option<Word>,
    bool_ty: Option<Word>,
    sampler_ty: Option<Word>,
    int_types: HashMap<(u32, u32), Word>,
    float_types: HashMap<u32, Word>,
    vec_types: HashMap<(Word, u32), Word>,
    mat_types: HashMap<(Word, u32), Word>,
    ptr_types: HashMap<(spirv::StorageClass, Word), Word>,
    arr_types: HashMap<(Word, Word), Word>,
    rt_arr_types: HashMap<Word, Word>,
    sampled_img_types: HashMap<Word, Word>,
    /// Zero-allocation O(1) caches for scalar constants.
    const_b32: HashMap<(Word, u32), Word>,
    const_b64: HashMap<(Word, u64), Word>,
    const_true: HashMap<Word, Word>,
    const_false: HashMap<Word, Word>,
    const_null: HashMap<Word, Word>,
    /// Deduplication cache for composite constants.
    constants: HashMap<ConstantKey, Word>,
}

impl Module {
    /// Create a new empty module targeting the given SPIR-V version.
    ///
    /// `major` and `minor` are the SPIR-V version components (e.g. 1, 5 for
    /// SPIR-V 1.5).
    #[must_use]
    pub fn new(major: u8, minor: u8) -> Self {
        let mut builder = dr::Builder::new();
        builder.set_version(major, minor);
        Self {
            builder,
            glsl_ext_id: None,
            void_ty: None,
            bool_ty: None,
            sampler_ty: None,
            int_types: HashMap::new(),
            float_types: HashMap::new(),
            vec_types: HashMap::new(),
            mat_types: HashMap::new(),
            ptr_types: HashMap::new(),
            arr_types: HashMap::new(),
            rt_arr_types: HashMap::new(),
            sampled_img_types: HashMap::new(),
            const_b32: HashMap::new(),
            const_b64: HashMap::new(),
            const_true: HashMap::new(),
            const_false: HashMap::new(),
            const_null: HashMap::new(),
            constants: HashMap::new(),
        }
    }

    // -- ID management -----------------------------------------------------

    /// Allocate a fresh result ID.
    pub fn id(&mut self) -> Word {
        self.builder.id()
    }

    // -- Module-level declarations -----------------------------------------

    /// Register a required capability.
    pub fn add_capability(&mut self, cap: spirv::Capability) {
        self.builder.capability(cap);
    }

    /// Register a required extension.
    pub fn add_extension(&mut self, ext: impl Into<String>) {
        self.builder.extension(ext);
    }

    /// Import an extended instruction set, returning its ID (deduplicated).
    pub fn add_ext_inst_import(&mut self, name: impl Into<String>) -> Word {
        self.builder.ext_inst_import(name)
    }

    /// Set the addressing and memory model.
    pub fn set_memory_model(
        &mut self,
        addressing: spirv::AddressingModel,
        memory: spirv::MemoryModel,
    ) {
        self.builder.memory_model(addressing, memory);
    }

    /// Add an entry point.
    pub fn add_entry_point(
        &mut self,
        model: spirv::ExecutionModel,
        entry: Word,
        name: impl Into<String>,
        interface: impl AsRef<[Word]>,
    ) {
        self.builder
            .entry_point(model, entry, name, interface.as_ref());
    }

    /// Add an execution mode with no extra operands.
    pub fn add_execution_mode(&mut self, entry: Word, mode: spirv::ExecutionMode) {
        self.builder.execution_mode(entry, mode, []);
    }

    /// Add an execution mode with extra literal operands.
    pub fn add_execution_mode_with(
        &mut self,
        entry: Word,
        mode: spirv::ExecutionMode,
        args: impl AsRef<[u32]>,
    ) {
        self.builder.execution_mode(entry, mode, args.as_ref());
    }

    // -- Debug / annotations -----------------------------------------------

    /// Attach a debug name to an ID.
    pub fn name(&mut self, target: Word, name: impl Into<String>) {
        self.builder.name(target, name);
    }

    /// Attach a debug member name.
    pub fn member_name(&mut self, target: Word, member: u32, name: impl Into<String>) {
        self.builder.member_name(target, member, name);
    }

    /// Decorate an ID (no extra operands).
    pub fn decorate(
        &mut self,
        target: Word,
        decoration: spirv::Decoration,
        operands: impl AsRef<[Operand]>,
    ) {
        self.builder
            .decorate(target, decoration, operands.as_ref().iter().cloned());
    }

    /// Decorate a struct member.
    pub fn member_decorate(
        &mut self,
        target: Word,
        member: u32,
        decoration: spirv::Decoration,
        operands: impl AsRef<[Operand]>,
    ) {
        self.builder.member_decorate(
            target,
            member,
            decoration,
            operands.as_ref().iter().cloned(),
        );
    }

    // -- Type declarations (O(1) cached over rspirv) -----------------------

    /// `OpTypeVoid`
    pub fn type_void(&mut self) -> Word {
        *self.void_ty.get_or_insert_with(|| self.builder.type_void())
    }

    /// `OpTypeBool`
    pub fn type_bool(&mut self) -> Word {
        *self.bool_ty.get_or_insert_with(|| self.builder.type_bool())
    }

    /// `OpTypeInt`
    pub fn type_int(&mut self, width: u32, signedness: u32) -> Word {
        *self
            .int_types
            .entry((width, signedness))
            .or_insert_with(|| self.builder.type_int(width, signedness))
    }

    /// `OpTypeFloat`
    pub fn type_float(&mut self, width: u32) -> Word {
        *self
            .float_types
            .entry(width)
            .or_insert_with(|| self.builder.type_float(width))
    }

    /// `OpTypeVector`
    pub fn type_vector(&mut self, component_type: Word, count: u32) -> Word {
        *self
            .vec_types
            .entry((component_type, count))
            .or_insert_with(|| self.builder.type_vector(component_type, count))
    }

    /// `OpTypeMatrix`
    pub fn type_matrix(&mut self, column_type: Word, count: u32) -> Word {
        *self
            .mat_types
            .entry((column_type, count))
            .or_insert_with(|| self.builder.type_matrix(column_type, count))
    }

    /// `OpTypeImage`
    #[allow(clippy::too_many_arguments)]
    pub fn type_image(
        &mut self,
        sampled_type: Word,
        dim: spirv::Dim,
        depth: u32,
        arrayed: u32,
        ms: u32,
        sampled: u32,
        format: spirv::ImageFormat,
        access: Option<spirv::AccessQualifier>,
    ) -> Word {
        self.builder.type_image(
            sampled_type,
            dim,
            depth,
            arrayed,
            ms,
            sampled,
            format,
            access,
        )
    }

    /// `OpTypeSampler`
    pub fn type_sampler(&mut self) -> Word {
        *self
            .sampler_ty
            .get_or_insert_with(|| self.builder.type_sampler())
    }

    /// `OpTypeSampledImage`
    pub fn type_sampled_image(&mut self, image_type: Word) -> Word {
        *self
            .sampled_img_types
            .entry(image_type)
            .or_insert_with(|| self.builder.type_sampled_image(image_type))
    }

    /// `OpTypeArray`
    pub fn type_array(&mut self, element_type: Word, length: Word) -> Word {
        *self
            .arr_types
            .entry((element_type, length))
            .or_insert_with(|| self.builder.type_array(element_type, length))
    }

    /// `OpTypeRuntimeArray`
    pub fn type_runtime_array(&mut self, element_type: Word) -> Word {
        *self
            .rt_arr_types
            .entry(element_type)
            .or_insert_with(|| self.builder.type_runtime_array(element_type))
    }

    /// `OpTypeStruct`
    pub fn type_struct(&mut self, member_types: impl AsRef<[Word]>) -> Word {
        self.builder
            .type_struct(member_types.as_ref().iter().copied())
    }

    /// `OpTypeStruct` with a guaranteed fresh, non-deduplicated result ID.
    ///
    /// Unlike [`Self::type_struct`], this never reuses an existing struct with
    /// identical member types.  Use this for `Block`, `BufferBlock`, or
    /// `gl_PerVertex` structs whose decorations (`Block`, `BuiltIn`,
    /// `PassthroughNV`, `XfbBuffer`, `Offset`, etc.) must not collide or
    /// duplicate across distinct interface blocks.
    pub fn type_struct_unique(&mut self, member_types: impl AsRef<[Word]>) -> Word {
        let id = self.builder.id();
        self.builder
            .type_struct_id(Some(id), member_types.as_ref().iter().copied())
    }

    /// `OpTypePointer`
    pub fn type_pointer(
        &mut self,
        result_id: Option<Word>,
        storage_class: spirv::StorageClass,
        pointee_type: Word,
    ) -> Word {
        if result_id.is_none() {
            return *self
                .ptr_types
                .entry((storage_class, pointee_type))
                .or_insert_with(|| self.builder.type_pointer(None, storage_class, pointee_type));
        }
        self.builder
            .type_pointer(result_id, storage_class, pointee_type)
    }

    /// `OpTypeFunction`
    pub fn type_function(&mut self, return_type: Word, param_types: impl AsRef<[Word]>) -> Word {
        self.builder
            .type_function(return_type, param_types.as_ref().to_vec())
    }

    // -- Constants (O(1) zero-allocation deduplication) --------------------

    /// `OpConstantTrue`
    pub fn constant_true(&mut self, result_type: Word) -> Word {
        *self
            .const_true
            .entry(result_type)
            .or_insert_with(|| self.builder.constant_true(result_type))
    }

    /// `OpConstantFalse`
    pub fn constant_false(&mut self, result_type: Word) -> Word {
        *self
            .const_false
            .entry(result_type)
            .or_insert_with(|| self.builder.constant_false(result_type))
    }

    /// `OpConstant` with a 32-bit value.
    pub fn constant_bit32(&mut self, result_type: Word, value: u32) -> Word {
        *self
            .const_b32
            .entry((result_type, value))
            .or_insert_with(|| self.builder.constant_bit32(result_type, value))
    }

    /// `OpConstant` with a 64-bit value.
    pub fn constant_bit64(&mut self, result_type: Word, value: u64) -> Word {
        *self
            .const_b64
            .entry((result_type, value))
            .or_insert_with(|| self.builder.constant_bit64(result_type, value))
    }

    /// `OpConstantComposite`
    pub fn constant_composite(
        &mut self,
        result_type: Word,
        constituents: impl AsRef<[Word]>,
    ) -> Word {
        let ops: Vec<Operand> = constituents
            .as_ref()
            .iter()
            .map(|&w| Operand::IdRef(w))
            .collect();
        let words: Vec<Word> = constituents.as_ref().to_vec();
        dedup_const!(
            self,
            spirv::Op::ConstantComposite,
            Some(result_type),
            ops,
            self.builder
                .constant_composite(result_type, words.iter().copied())
        )
    }

    /// `OpConstantNull`
    pub fn constant_null(&mut self, result_type: Word) -> Word {
        *self
            .const_null
            .entry(result_type)
            .or_insert_with(|| self.builder.constant_null(result_type))
    }

    // -- Variables ---------------------------------------------------------

    /// `OpVariable`
    pub fn variable(
        &mut self,
        result_type: Word,
        result_id: Option<Word>,
        storage_class: spirv::StorageClass,
        initializer: Option<Word>,
    ) -> Word {
        self.builder
            .variable(result_type, result_id, storage_class, initializer)
    }

    /// Register a global variable (adds to `types_global_values` section).
    ///
    /// In rspirv, variables declared outside a function block are
    /// automatically placed in the global section by the builder.
    /// This method exists for API compat.
    #[allow(clippy::unused_self)]
    pub const fn add_global_variable(&self, _var: Word) {}

    // -- Functions ---------------------------------------------------------

    /// Begin a function definition.
    pub fn begin_function(
        &mut self,
        return_type: Word,
        result_id: Option<Word>,
        control: spirv::FunctionControl,
        function_type: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .begin_function(return_type, result_id, control, function_type)
    }

    /// Declare a function parameter.
    pub fn function_parameter(&mut self, result_type: Word) -> Result<Word, dr::Error> {
        self.builder.function_parameter(result_type)
    }

    /// End the current function.
    pub fn end_function(&mut self) -> Result<(), dr::Error> {
        self.builder.end_function()
    }

    /// `OpFunctionCall`
    pub fn function_call(
        &mut self,
        result_type: Word,
        function: Word,
        args: impl AsRef<[Word]>,
    ) -> Result<Word, dr::Error> {
        self.builder
            .function_call(result_type, None, function, args.as_ref().iter().copied())
    }

    // -- Control flow ------------------------------------------------------

    /// Begin a new basic block with `OpLabel`.
    pub fn begin_block(&mut self, label_id: Option<Word>) -> Result<Word, dr::Error> {
        self.builder.begin_block(label_id)
    }

    /// `OpBranch`
    pub fn branch(&mut self, target: Word) -> Result<(), dr::Error> {
        self.builder.branch(target)
    }

    /// `OpBranchConditional`
    pub fn branch_conditional(
        &mut self,
        condition: Word,
        true_label: Word,
        false_label: Word,
        weights: impl AsRef<[u32]>,
    ) -> Result<(), dr::Error> {
        self.builder.branch_conditional(
            condition,
            true_label,
            false_label,
            weights.as_ref().iter().copied(),
        )
    }

    /// `OpSwitch`
    pub fn switch(
        &mut self,
        selector: Word,
        default: Word,
        targets: impl AsRef<[(u32, Word)]>,
    ) -> Result<(), dr::Error> {
        let tgts: Vec<(Operand, spirv::Word)> = targets
            .as_ref()
            .iter()
            .map(|&(lit, lbl)| (Operand::LiteralBit32(lit), lbl))
            .collect();
        self.builder.switch(selector, default, tgts)
    }

    /// `OpSelectionMerge`
    pub fn selection_merge(
        &mut self,
        merge_block: Word,
        control: spirv::SelectionControl,
    ) -> Result<(), dr::Error> {
        self.builder.selection_merge(merge_block, control)
    }

    /// `OpLoopMerge`
    pub fn loop_merge(
        &mut self,
        merge_block: Word,
        continue_target: Word,
        control: spirv::LoopControl,
    ) -> Result<(), dr::Error> {
        self.builder
            .loop_merge(merge_block, continue_target, control, [])
    }

    /// `OpReturn`
    pub fn ret(&mut self) -> Result<(), dr::Error> {
        self.builder.ret()
    }

    /// `OpReturnValue`
    pub fn ret_value(&mut self, value: Word) -> Result<(), dr::Error> {
        self.builder.ret_value(value)
    }

    /// `OpKill` (discard fragment).
    pub fn kill(&mut self) -> Result<(), dr::Error> {
        self.builder.kill()
    }

    /// `OpDemoteToHelperInvocation`
    ///
    /// Unlike [`Self::kill`] this does not terminate the block, so it cannot go
    /// through the `rspirv` builder method, which closes the current block.
    pub fn demote_to_helper_invocation(&mut self) -> Result<(), dr::Error> {
        self.builder.insert_into_block(
            dr::InsertPoint::End,
            dr::Instruction::new(spirv::Op::DemoteToHelperInvocation, None, None, Vec::new()),
        )
    }

    /// `OpIsHelperInvocationEXT`
    pub fn is_helper_invocation_ext(&mut self, result_type: Word) -> Result<Word, dr::Error> {
        self.builder.is_helper_invocation_ext(result_type, None)
    }

    /// `OpUnreachable`
    pub fn unreachable(&mut self) -> Result<(), dr::Error> {
        self.builder.unreachable()
    }

    /// `OpPhi`
    pub fn phi(
        &mut self,
        result_type: Word,
        incoming: impl AsRef<[(Word, Word)]>,
    ) -> Result<Word, dr::Error> {
        self.builder
            .phi(result_type, None, incoming.as_ref().iter().copied())
    }

    // -- Memory operations -------------------------------------------------

    /// `OpLoad`
    pub fn load(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory_access: Option<spirv::MemoryAccess>,
    ) -> Result<Word, dr::Error> {
        self.builder
            .load(result_type, None, pointer, memory_access, [])
    }

    /// `OpLoad` with `Aligned` memory operand (required for `PhysicalStorageBuffer`).
    pub fn load_aligned(
        &mut self,
        result_type: Word,
        pointer: Word,
        alignment: u32,
    ) -> Result<Word, dr::Error> {
        self.builder.load(
            result_type,
            None,
            pointer,
            Some(spirv::MemoryAccess::ALIGNED),
            [Operand::LiteralBit32(alignment)],
        )
    }

    /// `OpStore`
    pub fn store(
        &mut self,
        pointer: Word,
        object: Word,
        memory_access: Option<spirv::MemoryAccess>,
    ) -> Result<(), dr::Error> {
        self.builder.store(pointer, object, memory_access, [])
    }

    /// `OpStore` with `Aligned` memory operand (required for `PhysicalStorageBuffer`).
    pub fn store_aligned(
        &mut self,
        pointer: Word,
        object: Word,
        alignment: u32,
    ) -> Result<(), dr::Error> {
        self.builder.store(
            pointer,
            object,
            Some(spirv::MemoryAccess::ALIGNED),
            [Operand::LiteralBit32(alignment)],
        )
    }

    /// `OpConvertUToPtr` (converts a 64-bit integer address into a `PhysicalStorageBuffer` pointer).
    pub fn convert_u_to_ptr(
        &mut self,
        result_type: Word,
        integer_value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .convert_u_to_ptr(result_type, None, integer_value)
    }

    /// `OpAccessChain`
    pub fn access_chain(
        &mut self,
        result_type: Word,
        base: Word,
        indices: impl AsRef<[Word]>,
    ) -> Result<Word, dr::Error> {
        self.builder
            .access_chain(result_type, None, base, indices.as_ref().iter().copied())
    }

    /// `OpImageTexelPointer`
    pub fn image_texel_pointer(
        &mut self,
        result_type: Word,
        image: Word,
        coordinate: Word,
        sample: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .image_texel_pointer(result_type, None, image, coordinate, sample)
    }

    // -- Image operations --------------------------------------------------

    /// `OpSampledImage`
    pub fn sampled_image(
        &mut self,
        result_type: Word,
        image: Word,
        sampler: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .sampled_image(result_type, None, image, sampler)
    }

    /// `OpImageRead`
    pub fn image_read(
        &mut self,
        result_type: Word,
        image: Word,
        coordinate: Word,
        image_operands: Option<spirv::ImageOperands>,
        additional: impl AsRef<[Operand]>,
    ) -> Result<Word, dr::Error> {
        self.builder.image_read(
            result_type,
            None,
            image,
            coordinate,
            image_operands,
            additional.as_ref().iter().cloned(),
        )
    }

    /// `OpImageWrite`
    pub fn image_write(
        &mut self,
        image: Word,
        coordinate: Word,
        texel: Word,
        image_operands: Option<spirv::ImageOperands>,
        additional: impl AsRef<[Operand]>,
    ) -> Result<(), dr::Error> {
        self.builder.image_write(
            image,
            coordinate,
            texel,
            image_operands,
            additional.as_ref().iter().cloned(),
        )
    }

    /// `OpImageSampleImplicitLod`
    #[allow(clippy::type_complexity)]
    pub fn image_sample_implicit_lod(
        &mut self,
        result_type: Word,
        sampled_image: Word,
        coordinate: Word,
        image_operands: Option<spirv::ImageOperands>,
        additional: impl AsRef<[Operand]>,
    ) -> Result<Word, dr::Error> {
        self.builder.image_sample_implicit_lod(
            result_type,
            None,
            sampled_image,
            coordinate,
            image_operands,
            additional.as_ref().iter().cloned(),
        )
    }

    /// `OpImageSampleExplicitLod`
    pub fn image_sample_explicit_lod(
        &mut self,
        result_type: Word,
        sampled_image: Word,
        coordinate: Word,
        image_operands: spirv::ImageOperands,
        additional: impl AsRef<[Operand]>,
    ) -> Result<Word, dr::Error> {
        self.builder.image_sample_explicit_lod(
            result_type,
            None,
            sampled_image,
            coordinate,
            image_operands,
            additional.as_ref().iter().cloned(),
        )
    }

    /// `OpImageSampleDrefImplicitLod`
    pub fn image_sample_dref_implicit_lod(
        &mut self,
        result_type: Word,
        sampled_image: Word,
        coordinate: Word,
        dref: Word,
        image_operands: Option<spirv::ImageOperands>,
        additional: impl AsRef<[Operand]>,
    ) -> Result<Word, dr::Error> {
        self.builder.image_sample_dref_implicit_lod(
            result_type,
            None,
            sampled_image,
            coordinate,
            dref,
            image_operands,
            additional.as_ref().iter().cloned(),
        )
    }

    /// `OpImageSampleDrefExplicitLod`
    pub fn image_sample_dref_explicit_lod(
        &mut self,
        result_type: Word,
        sampled_image: Word,
        coordinate: Word,
        dref: Word,
        image_operands: spirv::ImageOperands,
        additional: impl AsRef<[Operand]>,
    ) -> Result<Word, dr::Error> {
        self.builder.image_sample_dref_explicit_lod(
            result_type,
            None,
            sampled_image,
            coordinate,
            dref,
            image_operands,
            additional.as_ref().iter().cloned(),
        )
    }

    /// `OpImageFetch`
    pub fn image_fetch(
        &mut self,
        result_type: Word,
        image: Word,
        coordinate: Word,
        image_operands: Option<spirv::ImageOperands>,
        additional: impl AsRef<[Operand]>,
    ) -> Result<Word, dr::Error> {
        self.builder.image_fetch(
            result_type,
            None,
            image,
            coordinate,
            image_operands,
            additional.as_ref().iter().cloned(),
        )
    }

    /// `OpImageGather`
    pub fn image_gather(
        &mut self,
        result_type: Word,
        sampled_image: Word,
        coordinate: Word,
        component: Word,
        image_operands: Option<spirv::ImageOperands>,
        additional: impl AsRef<[Operand]>,
    ) -> Result<Word, dr::Error> {
        self.builder.image_gather(
            result_type,
            None,
            sampled_image,
            coordinate,
            component,
            image_operands,
            additional.as_ref().iter().cloned(),
        )
    }

    /// `OpImageDrefGather`
    #[allow(clippy::too_many_arguments)]
    pub fn image_dref_gather(
        &mut self,
        result_type: Word,
        sampled_image: Word,
        coordinate: Word,
        d_ref: Word,
        image_operands: Option<spirv::ImageOperands>,
        additional: impl AsRef<[Operand]>,
    ) -> Result<Word, dr::Error> {
        self.builder.image_dref_gather(
            result_type,
            None,
            sampled_image,
            coordinate,
            d_ref,
            image_operands,
            additional.as_ref().iter().cloned(),
        )
    }

    /// `OpImageQueryLod`
    pub fn image_query_lod(
        &mut self,
        result_type: Word,
        sampled_image: Word,
        coordinate: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .image_query_lod(result_type, None, sampled_image, coordinate)
    }

    /// `OpImageQuerySize`
    pub fn image_query_size(&mut self, result_type: Word, image: Word) -> Result<Word, dr::Error> {
        self.builder.image_query_size(result_type, None, image)
    }

    /// `OpImageQuerySizeLod`
    pub fn image_query_size_lod(
        &mut self,
        result_type: Word,
        image: Word,
        lod: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .image_query_size_lod(result_type, None, image, lod)
    }

    /// `OpImageQueryLevels`
    pub fn image_query_levels(
        &mut self,
        result_type: Word,
        image: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.image_query_levels(result_type, None, image)
    }

    /// `OpImageQuerySamples`
    pub fn image_query_samples(
        &mut self,
        result_type: Word,
        image: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.image_query_samples(result_type, None, image)
    }

    /// `OpImage` -- extract image from sampled image.
    pub fn image(&mut self, result_type: Word, sampled_image: Word) -> Result<Word, dr::Error> {
        self.builder.image(result_type, None, sampled_image)
    }

    // -- Composite operations ----------------------------------------------

    /// `OpCompositeConstruct`
    pub fn composite_construct(
        &mut self,
        result_type: Word,
        constituents: impl AsRef<[Word]>,
    ) -> Result<Word, dr::Error> {
        self.builder
            .composite_construct(result_type, None, constituents.as_ref().iter().copied())
    }

    /// `OpCompositeExtract`
    pub fn composite_extract(
        &mut self,
        result_type: Word,
        composite: Word,
        indices: impl AsRef<[u32]>,
    ) -> Result<Word, dr::Error> {
        self.builder.composite_extract(
            result_type,
            None,
            composite,
            indices.as_ref().iter().copied(),
        )
    }

    /// `OpCompositeInsert`
    pub fn composite_insert(
        &mut self,
        result_type: Word,
        object: Word,
        composite: Word,
        indices: impl AsRef<[u32]>,
    ) -> Result<Word, dr::Error> {
        self.builder.composite_insert(
            result_type,
            None,
            object,
            composite,
            indices.as_ref().iter().copied(),
        )
    }

    /// `OpVectorExtractDynamic`
    pub fn vector_extract_dynamic(
        &mut self,
        result_type: Word,
        vector: Word,
        index: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .vector_extract_dynamic(result_type, None, vector, index)
    }

    /// `OpVectorShuffle`
    pub fn vector_shuffle(
        &mut self,
        result_type: Word,
        vector1: Word,
        vector2: Word,
        components: impl AsRef<[u32]>,
    ) -> Result<Word, dr::Error> {
        self.builder.vector_shuffle(
            result_type,
            None,
            vector1,
            vector2,
            components.as_ref().iter().copied(),
        )
    }

    /// `OpCopyObject`
    pub fn copy_object(&mut self, result_type: Word, operand: Word) -> Result<Word, dr::Error> {
        self.builder.copy_object(result_type, None, operand)
    }

    /// `OpSelect`
    pub fn select(
        &mut self,
        result_type: Word,
        condition: Word,
        obj_true: Word,
        obj_false: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .select(result_type, None, condition, obj_true, obj_false)
    }

    /// `OpBitcast`
    pub fn bitcast(&mut self, result_type: Word, operand: Word) -> Result<Word, dr::Error> {
        self.builder.bitcast(result_type, None, operand)
    }

    /// `OpCopyObject` with an explicit pre-allocated result ID (for SSA loop back-edge phis).
    pub fn copy_object_with_id(
        &mut self,
        result_type: Word,
        result_id: Word,
        operand: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .copy_object(result_type, Some(result_id), operand)
    }

    // -- Conversion operations ---------------------------------------------

    /// `OpConvertFToU`
    pub fn convert_f_to_u(&mut self, result_type: Word, value: Word) -> Result<Word, dr::Error> {
        self.builder.convert_f_to_u(result_type, None, value)
    }

    /// `OpConvertFToS`
    pub fn convert_f_to_s(&mut self, result_type: Word, value: Word) -> Result<Word, dr::Error> {
        self.builder.convert_f_to_s(result_type, None, value)
    }

    /// `OpConvertSToF`
    pub fn convert_s_to_f(&mut self, result_type: Word, value: Word) -> Result<Word, dr::Error> {
        self.builder.convert_s_to_f(result_type, None, value)
    }

    /// `OpConvertUToF`
    pub fn convert_u_to_f(&mut self, result_type: Word, value: Word) -> Result<Word, dr::Error> {
        self.builder.convert_u_to_f(result_type, None, value)
    }

    /// `OpUConvert`
    pub fn u_convert(&mut self, result_type: Word, value: Word) -> Result<Word, dr::Error> {
        self.builder.u_convert(result_type, None, value)
    }

    /// `OpSConvert`
    pub fn s_convert(&mut self, result_type: Word, value: Word) -> Result<Word, dr::Error> {
        self.builder.s_convert(result_type, None, value)
    }

    /// `OpFConvert`
    pub fn f_convert(&mut self, result_type: Word, value: Word) -> Result<Word, dr::Error> {
        self.builder.f_convert(result_type, None, value)
    }

    // -- Arithmetic --------------------------------------------------------

    /// `OpSNegate`
    pub fn s_negate(&mut self, result_type: Word, operand: Word) -> Result<Word, dr::Error> {
        self.builder.s_negate(result_type, None, operand)
    }

    /// `OpFNegate`
    pub fn f_negate(&mut self, result_type: Word, operand: Word) -> Result<Word, dr::Error> {
        self.builder.f_negate(result_type, None, operand)
    }

    /// `OpIAdd`
    pub fn i_add(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.i_add(result_type, None, a, b)
    }

    /// `OpFAdd`
    pub fn f_add(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.f_add(result_type, None, a, b)
    }

    /// `OpISub`
    pub fn i_sub(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.i_sub(result_type, None, a, b)
    }

    /// `OpFSub`
    pub fn f_sub(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.f_sub(result_type, None, a, b)
    }

    /// `OpIMul`
    pub fn i_mul(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.i_mul(result_type, None, a, b)
    }

    /// `OpFMul`
    pub fn f_mul(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.f_mul(result_type, None, a, b)
    }

    /// `OpUDiv`
    pub fn u_div(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.u_div(result_type, None, a, b)
    }

    /// `OpSDiv`
    pub fn s_div(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.s_div(result_type, None, a, b)
    }

    /// `OpFDiv`
    pub fn f_div(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.f_div(result_type, None, a, b)
    }

    /// `OpUMod`
    pub fn u_mod(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.u_mod(result_type, None, a, b)
    }

    /// `OpSRem`
    pub fn s_rem(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.s_rem(result_type, None, a, b)
    }

    /// `OpSMod`
    pub fn s_mod(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.s_mod(result_type, None, a, b)
    }

    /// `OpFRem`
    pub fn f_rem(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.f_rem(result_type, None, a, b)
    }

    /// `OpFMod`
    pub fn f_mod(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.f_mod(result_type, None, a, b)
    }

    /// `OpSMulExtended`
    pub fn s_mul_extended(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.s_mul_extended(result_type, None, a, b)
    }

    /// `OpUMulExtended`
    pub fn u_mul_extended(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.u_mul_extended(result_type, None, a, b)
    }

    // -- Bit operations ----------------------------------------------------

    /// `OpShiftLeftLogical`
    pub fn shift_left_logical(
        &mut self,
        result_type: Word,
        base: Word,
        shift: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .shift_left_logical(result_type, None, base, shift)
    }

    /// `OpShiftRightArithmetic`
    pub fn shift_right_arithmetic(
        &mut self,
        result_type: Word,
        base: Word,
        shift: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .shift_right_arithmetic(result_type, None, base, shift)
    }

    /// `OpShiftRightLogical`
    pub fn shift_right_logical(
        &mut self,
        result_type: Word,
        base: Word,
        shift: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .shift_right_logical(result_type, None, base, shift)
    }

    /// `OpBitwiseAnd`
    pub fn bitwise_and(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.bitwise_and(result_type, None, a, b)
    }

    /// `OpBitwiseOr`
    pub fn bitwise_or(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.bitwise_or(result_type, None, a, b)
    }

    /// `OpBitwiseXor`
    pub fn bitwise_xor(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.bitwise_xor(result_type, None, a, b)
    }

    /// `OpNot`
    pub fn not(&mut self, result_type: Word, operand: Word) -> Result<Word, dr::Error> {
        self.builder.not(result_type, None, operand)
    }

    /// `OpBitFieldInsert`
    pub fn bit_field_insert(
        &mut self,
        result_type: Word,
        base: Word,
        insert: Word,
        offset: Word,
        count: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .bit_field_insert(result_type, None, base, insert, offset, count)
    }

    /// `OpBitFieldSExtract`
    pub fn bit_field_s_extract(
        &mut self,
        result_type: Word,
        base: Word,
        offset: Word,
        count: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .bit_field_s_extract(result_type, None, base, offset, count)
    }

    /// `OpBitFieldUExtract`
    pub fn bit_field_u_extract(
        &mut self,
        result_type: Word,
        base: Word,
        offset: Word,
        count: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .bit_field_u_extract(result_type, None, base, offset, count)
    }

    /// `OpBitReverse`
    pub fn bit_reverse(&mut self, result_type: Word, base: Word) -> Result<Word, dr::Error> {
        self.builder.bit_reverse(result_type, None, base)
    }

    /// `OpBitCount`
    pub fn bit_count(&mut self, result_type: Word, base: Word) -> Result<Word, dr::Error> {
        self.builder.bit_count(result_type, None, base)
    }

    // -- Relational / logical ----------------------------------------------

    /// `OpIEqual`
    pub fn i_equal(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.i_equal(result_type, None, a, b)
    }

    /// `OpINotEqual`
    pub fn i_not_equal(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.i_not_equal(result_type, None, a, b)
    }

    /// `OpULessThan`
    pub fn u_less_than(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.u_less_than(result_type, None, a, b)
    }

    /// `OpSLessThan`
    pub fn s_less_than(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.s_less_than(result_type, None, a, b)
    }

    /// `OpUGreaterThan`
    pub fn u_greater_than(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.u_greater_than(result_type, None, a, b)
    }

    /// `OpSGreaterThan`
    pub fn s_greater_than(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.s_greater_than(result_type, None, a, b)
    }

    /// `OpULessThanEqual`
    pub fn u_less_than_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.u_less_than_equal(result_type, None, a, b)
    }

    /// `OpSLessThanEqual`
    pub fn s_less_than_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.s_less_than_equal(result_type, None, a, b)
    }

    /// `OpUGreaterThanEqual`
    pub fn u_greater_than_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.u_greater_than_equal(result_type, None, a, b)
    }

    /// `OpSGreaterThanEqual`
    pub fn s_greater_than_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.s_greater_than_equal(result_type, None, a, b)
    }

    /// `OpFOrdEqual`
    pub fn f_ord_equal(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.f_ord_equal(result_type, None, a, b)
    }

    /// `OpFUnordEqual`
    pub fn f_unord_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.f_unord_equal(result_type, None, a, b)
    }

    /// `OpFOrdNotEqual`
    pub fn f_ord_not_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.f_ord_not_equal(result_type, None, a, b)
    }

    /// `OpFUnordNotEqual`
    pub fn f_unord_not_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.f_unord_not_equal(result_type, None, a, b)
    }

    /// `OpFOrdLessThan`
    pub fn f_ord_less_than(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.f_ord_less_than(result_type, None, a, b)
    }

    /// `OpFUnordLessThan`
    pub fn f_unord_less_than(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.f_unord_less_than(result_type, None, a, b)
    }

    /// `OpFOrdLessThanEqual`
    pub fn f_ord_less_than_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.f_ord_less_than_equal(result_type, None, a, b)
    }

    /// `OpFOrdGreaterThan`
    pub fn f_ord_greater_than(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.f_ord_greater_than(result_type, None, a, b)
    }

    /// `OpFOrdGreaterThanEqual`
    pub fn f_ord_greater_than_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .f_ord_greater_than_equal(result_type, None, a, b)
    }

    /// `OpLogicalAnd`
    pub fn logical_and(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.logical_and(result_type, None, a, b)
    }

    /// `OpLogicalOr`
    pub fn logical_or(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.logical_or(result_type, None, a, b)
    }

    /// `OpLogicalNot`
    pub fn logical_not(&mut self, result_type: Word, operand: Word) -> Result<Word, dr::Error> {
        self.builder.logical_not(result_type, None, operand)
    }

    /// `OpIsNan`
    pub fn is_nan(&mut self, result_type: Word, x: Word) -> Result<Word, dr::Error> {
        self.builder.is_nan(result_type, None, x)
    }

    // -- Derivative operations ---------------------------------------------

    /// `OpDPdx`
    pub fn d_pdx(&mut self, result_type: Word, p: Word) -> Result<Word, dr::Error> {
        self.builder.d_pdx(result_type, None, p)
    }

    /// `OpDPdy`
    pub fn d_pdy(&mut self, result_type: Word, p: Word) -> Result<Word, dr::Error> {
        self.builder.d_pdy(result_type, None, p)
    }

    // -- Atomic operations -------------------------------------------------

    /// `OpAtomicLoad`
    pub fn atomic_load(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_load(result_type, None, pointer, memory, semantics)
    }

    /// `OpAtomicStore`
    pub fn atomic_store(
        &mut self,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<(), dr::Error> {
        self.builder.atomic_store(pointer, memory, semantics, value)
    }

    /// `OpAtomicIAdd`
    pub fn atomic_i_add(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_i_add(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicISub`
    pub fn atomic_i_sub(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_i_sub(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicSMin`
    pub fn atomic_s_min(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_s_min(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicUMin`
    pub fn atomic_u_min(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_u_min(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicSMax`
    pub fn atomic_s_max(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_s_max(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicUMax`
    pub fn atomic_u_max(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_u_max(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicAnd`
    pub fn atomic_and(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_and(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicOr`
    pub fn atomic_or(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_or(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicXor`
    pub fn atomic_xor(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_xor(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicExchange`
    pub fn atomic_exchange(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_exchange(result_type, None, pointer, memory, semantics, value)
    }

    /// `OpAtomicIIncrement`
    pub fn atomic_i_increment(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_i_increment(result_type, None, pointer, memory, semantics)
    }

    /// `OpAtomicIDecrement`
    pub fn atomic_i_decrement(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        semantics: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .atomic_i_decrement(result_type, None, pointer, memory, semantics)
    }

    /// `OpAtomicCompareExchange`
    #[allow(clippy::too_many_arguments)]
    pub fn atomic_compare_exchange(
        &mut self,
        result_type: Word,
        pointer: Word,
        memory: Word,
        equal: Word,
        unequal: Word,
        value: Word,
        comparator: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.atomic_compare_exchange(
            result_type,
            None,
            pointer,
            memory,
            equal,
            unequal,
            value,
            comparator,
        )
    }

    // -- Barrier / synchronization -----------------------------------------

    /// `OpLogicalNotEqual`
    pub fn logical_not_equal(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.logical_not_equal(result_type, None, a, b)
    }

    /// `OpBeginInvocationInterlockEXT`
    pub fn begin_invocation_interlock_ext(&mut self) -> Result<(), dr::Error> {
        self.builder.begin_invocation_interlock_ext()
    }

    /// `OpEndInvocationInterlockEXT`
    pub fn end_invocation_interlock_ext(&mut self) -> Result<(), dr::Error> {
        self.builder.end_invocation_interlock_ext()
    }

    /// `OpMemoryBarrier`
    pub fn memory_barrier(&mut self, memory: Word, semantics: Word) -> Result<(), dr::Error> {
        self.builder.memory_barrier(memory, semantics)
    }

    /// `OpControlBarrier`
    pub fn control_barrier(
        &mut self,
        execution: Word,
        memory: Word,
        semantics: Word,
    ) -> Result<(), dr::Error> {
        self.builder.control_barrier(execution, memory, semantics)
    }

    // -- Geometry / tesselation -------------------------------------------

    /// `OpEmitVertex`
    pub fn emit_vertex(&mut self) -> Result<(), dr::Error> {
        self.builder.emit_vertex()
    }

    /// `OpEndPrimitive`
    pub fn end_primitive(&mut self) -> Result<(), dr::Error> {
        self.builder.end_primitive()
    }

    // -- Group operations --------------------------------------------------

    /// `OpGroupNonUniformBroadcast`
    pub fn group_non_uniform_broadcast(
        &mut self,
        result_type: Word,
        execution: Word,
        value: Word,
        id: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_broadcast(result_type, None, execution, value, id)
    }

    /// `OpGroupNonUniformQuadBroadcast`
    pub fn group_non_uniform_quad_broadcast(
        &mut self,
        result_type: Word,
        execution: Word,
        value: Word,
        index: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_quad_broadcast(result_type, None, execution, value, index)
    }

    /// `OpGroupNonUniformQuadSwap`
    ///
    /// `direction` is a constant: 0 is horizontal, 1 vertical and 2 diagonal.
    pub fn group_non_uniform_quad_swap(
        &mut self,
        result_type: Word,
        execution: Word,
        value: Word,
        direction: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_quad_swap(result_type, None, execution, value, direction)
    }

    /// `OpGroupNonUniformShuffle`
    pub fn group_non_uniform_shuffle(
        &mut self,
        result_type: Word,
        execution: Word,
        value: Word,
        id: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_shuffle(result_type, None, execution, value, id)
    }

    /// `OpGroupNonUniformShuffleDown`
    pub fn group_non_uniform_shuffle_down(
        &mut self,
        result_type: Word,
        execution: Word,
        value: Word,
        delta: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_shuffle_down(result_type, None, execution, value, delta)
    }

    /// `OpGroupNonUniformShuffleUp`
    pub fn group_non_uniform_shuffle_up(
        &mut self,
        result_type: Word,
        execution: Word,
        value: Word,
        delta: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_shuffle_up(result_type, None, execution, value, delta)
    }

    /// `OpGroupNonUniformShuffleXor`
    pub fn group_non_uniform_shuffle_xor(
        &mut self,
        result_type: Word,
        execution: Word,
        value: Word,
        mask: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_shuffle_xor(result_type, None, execution, value, mask)
    }

    /// `OpGroupNonUniformBallot`
    pub fn group_non_uniform_ballot(
        &mut self,
        result_type: Word,
        execution: Word,
        predicate: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_ballot(result_type, None, execution, predicate)
    }

    /// `OpGroupNonUniformAll`
    pub fn group_non_uniform_all(
        &mut self,
        result_type: Word,
        execution: Word,
        predicate: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_all(result_type, None, execution, predicate)
    }

    /// `OpGroupNonUniformAny`
    pub fn group_non_uniform_any(
        &mut self,
        result_type: Word,
        execution: Word,
        predicate: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_any(result_type, None, execution, predicate)
    }

    /// `OpGroupNonUniformAllEqual`
    pub fn group_non_uniform_all_equal(
        &mut self,
        result_type: Word,
        execution: Word,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_all_equal(result_type, None, execution, value)
    }

    /// `OpGroupNonUniformIAdd`
    pub fn group_non_uniform_i_add(
        &mut self,
        result_type: Word,
        execution: Word,
        operation: spirv::GroupOperation,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_i_add(result_type, None, execution, operation, value, None)
    }

    /// `OpGroupNonUniformSMin`
    pub fn group_non_uniform_s_min(
        &mut self,
        result_type: Word,
        execution: Word,
        operation: spirv::GroupOperation,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_s_min(result_type, None, execution, operation, value, None)
    }

    /// `OpGroupNonUniformUMin`
    pub fn group_non_uniform_u_min(
        &mut self,
        result_type: Word,
        execution: Word,
        operation: spirv::GroupOperation,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_u_min(result_type, None, execution, operation, value, None)
    }

    /// `OpGroupNonUniformSMax`
    pub fn group_non_uniform_s_max(
        &mut self,
        result_type: Word,
        execution: Word,
        operation: spirv::GroupOperation,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_s_max(result_type, None, execution, operation, value, None)
    }

    /// `OpGroupNonUniformUMax`
    pub fn group_non_uniform_u_max(
        &mut self,
        result_type: Word,
        execution: Word,
        operation: spirv::GroupOperation,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .group_non_uniform_u_max(result_type, None, execution, operation, value, None)
    }

    /// `OpGroupNonUniformBitwiseAnd`
    pub fn group_non_uniform_bitwise_and(
        &mut self,
        result_type: Word,
        execution: Word,
        operation: spirv::GroupOperation,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.group_non_uniform_bitwise_and(
            result_type,
            None,
            execution,
            operation,
            value,
            None,
        )
    }

    /// `OpGroupNonUniformBitwiseOr`
    pub fn group_non_uniform_bitwise_or(
        &mut self,
        result_type: Word,
        execution: Word,
        operation: spirv::GroupOperation,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.group_non_uniform_bitwise_or(
            result_type,
            None,
            execution,
            operation,
            value,
            None,
        )
    }

    /// `OpGroupNonUniformBitwiseXor`
    pub fn group_non_uniform_bitwise_xor(
        &mut self,
        result_type: Word,
        execution: Word,
        operation: spirv::GroupOperation,
        value: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.group_non_uniform_bitwise_xor(
            result_type,
            None,
            execution,
            operation,
            value,
            None,
        )
    }

    // -- Dot product -------------------------------------------------------

    /// `OpDot`
    pub fn dot(&mut self, result_type: Word, a: Word, b: Word) -> Result<Word, dr::Error> {
        self.builder.dot(result_type, None, a, b)
    }

    // -- Matrix / vector ---------------------------------------------------

    /// `OpVectorTimesScalar`
    pub fn vector_times_scalar(
        &mut self,
        result_type: Word,
        vector: Word,
        scalar: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .vector_times_scalar(result_type, None, vector, scalar)
    }

    /// `OpMatrixTimesScalar`
    pub fn matrix_times_scalar(
        &mut self,
        result_type: Word,
        matrix: Word,
        scalar: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .matrix_times_scalar(result_type, None, matrix, scalar)
    }

    /// `OpVectorTimesMatrix`
    pub fn vector_times_matrix(
        &mut self,
        result_type: Word,
        vector: Word,
        matrix: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .vector_times_matrix(result_type, None, vector, matrix)
    }

    /// `OpMatrixTimesVector`
    pub fn matrix_times_vector(
        &mut self,
        result_type: Word,
        matrix: Word,
        vector: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .matrix_times_vector(result_type, None, matrix, vector)
    }

    /// `OpMatrixTimesMatrix`
    pub fn matrix_times_matrix(
        &mut self,
        result_type: Word,
        left: Word,
        right: Word,
    ) -> Result<Word, dr::Error> {
        self.builder
            .matrix_times_matrix(result_type, None, left, right)
    }

    /// `OpTranspose`
    pub fn transpose(&mut self, result_type: Word, matrix: Word) -> Result<Word, dr::Error> {
        self.builder.transpose(result_type, None, matrix)
    }

    /// `OpOuterProduct`
    pub fn outer_product(
        &mut self,
        result_type: Word,
        a: Word,
        b: Word,
    ) -> Result<Word, dr::Error> {
        self.builder.outer_product(result_type, None, a, b)
    }

    // -- Array length ------------------------------------------------------

    /// `OpArrayLength`
    pub fn array_length(
        &mut self,
        result_type: Word,
        structure: Word,
        member: u32,
    ) -> Result<Word, dr::Error> {
        self.builder
            .array_length(result_type, None, structure, member)
    }

    // =====================================================================
    // GLSL.std.450 extended instruction helpers
    // =====================================================================

    /// Ensure the GLSL.std.450 extended instruction set is imported,
    /// returning the set ID.
    fn glsl_ext(&mut self) -> Word {
        if let Some(id) = self.glsl_ext_id {
            return id;
        }
        let id = self.builder.ext_inst_import("GLSL.std.450");
        self.glsl_ext_id = Some(id);
        id
    }

    /// Emit a GLSL.std.450 unary extended instruction.
    fn glsl_unary(&mut self, result_type: Word, op: GlslOp, x: Word) -> Result<Word, dr::Error> {
        let set = self.glsl_ext();
        self.builder
            .ext_inst(result_type, None, set, op as u32, [Operand::IdRef(x)])
    }

    /// Emit a GLSL.std.450 binary extended instruction.
    fn glsl_binary(
        &mut self,
        result_type: Word,
        op: GlslOp,
        x: Word,
        y: Word,
    ) -> Result<Word, dr::Error> {
        let set = self.glsl_ext();
        self.builder.ext_inst(
            result_type,
            None,
            set,
            op as u32,
            [Operand::IdRef(x), Operand::IdRef(y)],
        )
    }

    /// Emit a GLSL.std.450 ternary extended instruction.
    fn glsl_ternary(
        &mut self,
        result_type: Word,
        op: GlslOp,
        x: Word,
        y: Word,
        z: Word,
    ) -> Result<Word, dr::Error> {
        let set = self.glsl_ext();
        self.builder.ext_inst(
            result_type,
            None,
            set,
            op as u32,
            [Operand::IdRef(x), Operand::IdRef(y), Operand::IdRef(z)],
        )
    }

    // -- Unary GLSL functions ---------------------------------------------

    /// GLSL `round`.
    pub fn glsl_round(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Round, x)
    }

    /// GLSL `roundEven`.
    pub fn glsl_round_even(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::RoundEven, x)
    }

    /// GLSL `trunc`.
    pub fn glsl_trunc(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Trunc, x)
    }

    /// GLSL `abs` (float).
    pub fn glsl_f_abs(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::FAbs, x)
    }

    /// GLSL `abs` (signed int).
    pub fn glsl_s_abs(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::SAbs, x)
    }

    /// GLSL `sign` (float).
    pub fn glsl_f_sign(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::FSign, x)
    }

    /// GLSL `sign` (signed int).
    pub fn glsl_s_sign(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::SSign, x)
    }

    /// GLSL `floor`.
    pub fn glsl_floor(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Floor, x)
    }

    /// GLSL `ceil`.
    pub fn glsl_ceil(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Ceil, x)
    }

    /// GLSL `fract`.
    pub fn glsl_fract(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Fract, x)
    }

    /// GLSL `sin`.
    pub fn glsl_sin(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Sin, x)
    }

    /// GLSL `cos`.
    pub fn glsl_cos(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Cos, x)
    }

    /// GLSL `tan`.
    pub fn glsl_tan(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Tan, x)
    }

    /// GLSL `asin`.
    pub fn glsl_asin(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Asin, x)
    }

    /// GLSL `acos`.
    pub fn glsl_acos(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Acos, x)
    }

    /// GLSL `atan` (single argument).
    pub fn glsl_atan(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Atan, x)
    }

    /// GLSL `sinh`.
    pub fn glsl_sinh(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Sinh, x)
    }

    /// GLSL `cosh`.
    pub fn glsl_cosh(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Cosh, x)
    }

    /// GLSL `tanh`.
    pub fn glsl_tanh(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Tanh, x)
    }

    /// GLSL `exp`.
    pub fn glsl_exp(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Exp, x)
    }

    /// GLSL `log`.
    pub fn glsl_log(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Log, x)
    }

    /// GLSL `exp2`.
    pub fn glsl_exp2(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Exp2, x)
    }

    /// GLSL `log2`.
    pub fn glsl_log2(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Log2, x)
    }

    /// GLSL `sqrt`.
    pub fn glsl_sqrt(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Sqrt, x)
    }

    /// GLSL `inverseSqrt`.
    pub fn glsl_inverse_sqrt(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::InverseSqrt, x)
    }

    /// GLSL `length`.
    pub fn glsl_length(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Length, x)
    }

    /// GLSL `normalize`.
    pub fn glsl_normalize(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::Normalize, x)
    }

    /// GLSL `findLSB`.
    pub fn glsl_find_i_lsb(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::FindILsb, x)
    }

    /// GLSL `findMSB` (signed).
    pub fn glsl_find_s_msb(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::FindSMsb, x)
    }

    /// GLSL `findMSB` (unsigned).
    pub fn glsl_find_u_msb(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::FindUMsb, x)
    }

    /// GLSL `packSnorm4x8`.
    pub fn glsl_pack_snorm4x8(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::PackSnorm4x8, x)
    }

    /// GLSL `packUnorm4x8`.
    pub fn glsl_pack_unorm4x8(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::PackUnorm4x8, x)
    }

    /// GLSL `packSnorm2x16`.
    pub fn glsl_pack_snorm2x16(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::PackSnorm2x16, x)
    }

    /// GLSL `packUnorm2x16`.
    pub fn glsl_pack_unorm2x16(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::PackUnorm2x16, x)
    }

    /// GLSL `packHalf2x16`.
    pub fn glsl_pack_half2x16(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::PackHalf2x16, x)
    }

    /// GLSL `packDouble2x32`.
    pub fn glsl_pack_double2x32(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::PackDouble2x32, x)
    }

    /// GLSL `unpackSnorm2x16`.
    pub fn glsl_unpack_snorm2x16(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::UnpackSnorm2x16, x)
    }

    /// GLSL `unpackUnorm2x16`.
    pub fn glsl_unpack_unorm2x16(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::UnpackUnorm2x16, x)
    }

    /// GLSL `unpackHalf2x16`.
    pub fn glsl_unpack_half2x16(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::UnpackHalf2x16, x)
    }

    /// GLSL `unpackDouble2x32`.
    pub fn glsl_unpack_double2x32(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::UnpackDouble2x32, x)
    }

    /// GLSL `unpackSnorm4x8`.
    pub fn glsl_unpack_snorm4x8(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::UnpackSnorm4x8, x)
    }

    /// GLSL `unpackUnorm4x8`.
    pub fn glsl_unpack_unorm4x8(&mut self, rt: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_unary(rt, GlslOp::UnpackUnorm4x8, x)
    }

    // -- Binary GLSL functions --------------------------------------------

    /// GLSL `atan2`.
    pub fn glsl_atan2(&mut self, rt: Word, y: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::Atan2, y, x)
    }

    /// GLSL `pow`.
    pub fn glsl_pow(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::Pow, x, y)
    }

    /// GLSL `min` (float).
    pub fn glsl_f_min(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::FMin, x, y)
    }

    /// GLSL `min` (unsigned).
    pub fn glsl_u_min(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::UMin, x, y)
    }

    /// GLSL `min` (signed).
    pub fn glsl_s_min(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::SMin, x, y)
    }

    /// GLSL `max` (float).
    pub fn glsl_f_max(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::FMax, x, y)
    }

    /// GLSL `max` (unsigned).
    pub fn glsl_u_max(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::UMax, x, y)
    }

    /// GLSL `max` (signed).
    pub fn glsl_s_max(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::SMax, x, y)
    }

    /// GLSL `step`.
    pub fn glsl_step(&mut self, rt: Word, edge: Word, x: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::Step, edge, x)
    }

    /// GLSL `distance`.
    pub fn glsl_distance(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::Distance, x, y)
    }

    /// GLSL `cross`.
    pub fn glsl_cross(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::Cross, x, y)
    }

    /// GLSL `reflect`.
    pub fn glsl_reflect(&mut self, rt: Word, i: Word, n: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::Reflect, i, n)
    }

    /// GLSL `ldexp`.
    pub fn glsl_ldexp(&mut self, rt: Word, x: Word, exp: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::Ldexp, x, exp)
    }

    /// GLSL `nmin` (NaN-safe min).
    pub fn glsl_n_min(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::NMin, x, y)
    }

    /// GLSL `nmax` (NaN-safe max).
    pub fn glsl_n_max(&mut self, rt: Word, x: Word, y: Word) -> Result<Word, dr::Error> {
        self.glsl_binary(rt, GlslOp::NMax, x, y)
    }

    // -- Ternary GLSL functions -------------------------------------------

    /// GLSL `clamp` (float).
    pub fn glsl_f_clamp(
        &mut self,
        rt: Word,
        x: Word,
        min_val: Word,
        max_val: Word,
    ) -> Result<Word, dr::Error> {
        self.glsl_ternary(rt, GlslOp::FClamp, x, min_val, max_val)
    }

    /// GLSL `clamp` (unsigned).
    pub fn glsl_u_clamp(
        &mut self,
        rt: Word,
        x: Word,
        min_val: Word,
        max_val: Word,
    ) -> Result<Word, dr::Error> {
        self.glsl_ternary(rt, GlslOp::UClamp, x, min_val, max_val)
    }

    /// GLSL `clamp` (signed).
    pub fn glsl_s_clamp(
        &mut self,
        rt: Word,
        x: Word,
        min_val: Word,
        max_val: Word,
    ) -> Result<Word, dr::Error> {
        self.glsl_ternary(rt, GlslOp::SClamp, x, min_val, max_val)
    }

    /// GLSL `mix` (float).
    pub fn glsl_f_mix(&mut self, rt: Word, x: Word, y: Word, a: Word) -> Result<Word, dr::Error> {
        self.glsl_ternary(rt, GlslOp::FMix, x, y, a)
    }

    /// GLSL `smoothstep`.
    pub fn glsl_smooth_step(
        &mut self,
        rt: Word,
        edge0: Word,
        edge1: Word,
        x: Word,
    ) -> Result<Word, dr::Error> {
        self.glsl_ternary(rt, GlslOp::SmoothStep, edge0, edge1, x)
    }

    /// GLSL `fma`.
    pub fn glsl_fma(&mut self, rt: Word, a: Word, b: Word, c: Word) -> Result<Word, dr::Error> {
        self.glsl_ternary(rt, GlslOp::Fma, a, b, c)
    }

    /// GLSL `faceForward`.
    pub fn glsl_face_forward(
        &mut self,
        rt: Word,
        n: Word,
        i: Word,
        nref: Word,
    ) -> Result<Word, dr::Error> {
        self.glsl_ternary(rt, GlslOp::FaceForward, n, i, nref)
    }

    /// GLSL `refract`.
    pub fn glsl_refract(
        &mut self,
        rt: Word,
        i: Word,
        n: Word,
        eta: Word,
    ) -> Result<Word, dr::Error> {
        self.glsl_ternary(rt, GlslOp::Refract, i, n, eta)
    }

    /// GLSL `nclamp` (NaN-safe clamp).
    pub fn glsl_n_clamp(
        &mut self,
        rt: Word,
        x: Word,
        min_val: Word,
        max_val: Word,
    ) -> Result<Word, dr::Error> {
        self.glsl_ternary(rt, GlslOp::NClamp, x, min_val, max_val)
    }

    // =====================================================================
    // Generic extended instruction
    // =====================================================================

    /// Emit a raw `OpExtInst`.
    pub fn ext_inst(
        &mut self,
        result_type: Word,
        set: Word,
        instruction: u32,
        operands: impl IntoIterator<Item = Operand>,
    ) -> Result<Word, dr::Error> {
        self.builder
            .ext_inst(result_type, None, set, instruction, operands)
    }

    // =====================================================================
    // Serialization
    // =====================================================================

    /// Serialize the module to SPIR-V binary (as a `Vec<u8>`).
    ///
    /// Consumes the builder state.  The returned bytes are a valid SPIR-V
    /// binary module.
    #[must_use]
    pub fn generate(self) -> Vec<u8> {
        use rspirv::binary::Assemble;
        let module = self.builder.module();
        let words = module.assemble();
        // Convert Vec<u32> -> Vec<u8> in little-endian
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    /// Serialize the module to SPIR-V binary as `Vec<u32>` words.
    #[must_use]
    pub fn generate_words(self) -> Vec<u32> {
        use rspirv::binary::Assemble;
        let module = self.builder.module();
        module.assemble()
    }

    /// Access the underlying `rspirv` builder for advanced operations
    /// not covered by this wrapper.
    pub const fn inner(&mut self) -> &mut dr::Builder {
        &mut self.builder
    }

    // =====================================================================
    // Private helpers
    // =====================================================================

    // Constant deduplication is handled by the `dedup_const!` macro above
    // to avoid borrow checker issues with closures capturing `self`.
}

impl Default for Module {
    /// Creates a module targeting SPIR-V 1.5.
    fn default() -> Self {
        Self::new(1, 5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_struct_unique_allocates_distinct_ids_for_identical_members() {
        let mut m = Module::new(1, 3);
        let f32_ty = m.type_float(32);
        let v4_ty = m.type_vector(f32_ty, 4);

        let s1 = m.type_struct_unique([v4_ty, f32_ty]);
        let s2 = m.type_struct_unique([v4_ty, f32_ty]);
        assert_ne!(
            s1, s2,
            "type_struct_unique must allocate distinct IDs for identical member lists"
        );

        let words = m.generate_words();
        let mut struct_ids = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let op = words[i] & 0xFFFF;
            let len = (words[i] >> 16) as usize;
            if op == spirv::Op::TypeStruct as u32 {
                struct_ids.push(words[i + 1]);
            }
            i += len;
        }
        assert_eq!(struct_ids, vec![s1, s2]);
    }
}
