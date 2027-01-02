// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IR builder context for instruction emission.
//!
//! `EmitterContext` accumulates IR operations as decoded instructions are
//! translated.  Each `InstEmit*` function receives a mutable reference to
//! this context and uses its builder methods to produce IR nodes.

#![allow(
    clippy::missing_const_for_fn,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use std::collections::HashMap;
use std::sync::Arc;

use crate::decoders::block::Block;
use crate::decoders::decoded_program::FunctionType;
use crate::decoders::inst_op::InstOp;
use crate::descriptors::SetBindingPair;
use crate::enums::{SamplerType, TargetLanguage, TextureFormat};
use crate::gpu_accessor::GpuAccessor;
use crate::ir::texture_flags::TextureFlags;
use crate::ir::{
    Instruction, IrNode, Operand, OperandType, Operation, Register, RegisterType, StorageKind,
    TextureOperation,
};
use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::shader_definitions::ShaderDefinitions;
use crate::translation::translation_options::TranslationOptions;

// ---------------------------------------------------------------------------
// IR constants
// ---------------------------------------------------------------------------

/// Boolean false in the IR.
pub const IR_FALSE: i32 = 0;
/// Boolean true in the IR (all bits set).
pub const IR_TRUE: i32 = -1;

// ---------------------------------------------------------------------------
// Packed half modifiers
// ---------------------------------------------------------------------------

/// Modifiers of a `HALF2_ADD`, `HALF2_MUL` or `HALF2_FMA`, which has them as its last
/// source.
///
/// Operand `i` has the four bits from `4 * i`: the halves that its low and high lanes
/// read, the absolute value and the negation. The modifiers of the result follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Half2Flags(u32);

impl Half2Flags {
    /// Lanes of an operand that is used as it is.
    pub const PACKED: [u32; 2] = [0, 1];

    const OPERAND_BITS: usize = 4;
    const ABSOLUTE: u32 = 1 << 2;
    const NEGATE: u32 = 1 << 3;
    const SATURATE: u32 = 1 << 12;
    const FLUSH: u32 = 1 << 13;

    /// Decodes the flags source of an operation.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// The flags source of an operation.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Sets the modifiers of an operand. The negation comes after the absolute value.
    #[must_use]
    pub const fn with_operand(self, index: usize, lanes: [u32; 2], abs: bool, neg: bool) -> Self {
        let mut bits = (lanes[0] & 1) | ((lanes[1] & 1) << 1);
        if abs {
            bits |= Self::ABSOLUTE;
        }
        if neg {
            bits |= Self::NEGATE;
        }
        Self(self.0 | (bits << (index * Self::OPERAND_BITS)))
    }

    /// Sets whether the result is clamped to `0.0..=1.0`, with NaN as zero.
    #[must_use]
    pub const fn with_saturate(self, saturate: bool) -> Self {
        Self(self.0 | if saturate { Self::SATURATE } else { 0 })
    }

    /// Sets whether subnormal operands and results become zeros of the same sign.
    #[must_use]
    pub const fn with_flush(self, flush: bool) -> Self {
        Self(self.0 | if flush { Self::FLUSH } else { 0 })
    }

    /// The half that each lane of an operand reads.
    #[must_use]
    pub const fn lanes(self, index: usize) -> [u32; 2] {
        let bits = self.operand(index);
        [bits & 1, (bits >> 1) & 1]
    }

    /// Whether the absolute value of an operand is used.
    #[must_use]
    pub const fn absolute(self, index: usize) -> bool {
        self.operand(index) & Self::ABSOLUTE != 0
    }

    /// Whether an operand is negated.
    #[must_use]
    pub const fn negate(self, index: usize) -> bool {
        self.operand(index) & Self::NEGATE != 0
    }

    /// Whether the result is clamped to `0.0..=1.0`.
    #[must_use]
    pub const fn saturate(self) -> bool {
        self.0 & Self::SATURATE != 0
    }

    /// Whether subnormal operands and results become zeros of the same sign.
    #[must_use]
    pub const fn flush(self) -> bool {
        self.0 & Self::FLUSH != 0
    }

    const fn operand(self, index: usize) -> u32 {
        self.0 >> (index * Self::OPERAND_BITS)
    }
}

// ---------------------------------------------------------------------------
// Operand factory helpers (equivalent to C# OperandHelper)
// ---------------------------------------------------------------------------

static NEXT_LOCAL_ID: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static NEXT_LABEL_ID: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Creates an argument operand.
#[must_use]
pub fn argument(value: i32) -> Operand {
    Operand::with_value(OperandType::Argument, value)
}

/// Creates a constant-buffer operand.
#[must_use]
pub fn cbuf(slot: i32, offset: i32) -> Operand {
    Operand::from_cbuf(slot, offset)
}

/// Creates an integer constant operand.
#[must_use]
pub const fn const_val(value: i32) -> Operand {
    Operand::constant(value)
}

/// Creates a float constant operand.
#[must_use]
pub fn const_f(value: f32) -> Operand {
    Operand::with_value(OperandType::Constant, value.to_bits() as i32)
}

/// Creates a new label operand with a unique id.
#[must_use]
pub fn label() -> Operand {
    let id = NEXT_LABEL_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Operand::label(id)
}

/// Creates a new local-variable operand with a unique id.
#[must_use]
pub fn local() -> Operand {
    let id = NEXT_LOCAL_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Operand::local(id)
}

/// Creates a register operand, returning `Const(0)` for RZ or
/// `Const(IR_TRUE)` for PT.
#[must_use]
pub fn register(index: i32, reg_type: RegisterType) -> Operand {
    register_from(Register::new(index, reg_type))
}

/// Creates a register operand from a `Register` value.
#[must_use]
pub fn register_from(reg: Register) -> Operand {
    if reg.is_rz() || reg.is_urz() {
        return const_val(0);
    }
    if reg.is_pt() || reg.is_upt() {
        return const_val(IR_TRUE);
    }
    Operand::from_register(reg)
}

/// Creates an undefined operand.
#[must_use]
pub const fn undef() -> Operand {
    Operand::undefined()
}

// ---------------------------------------------------------------------------
// Block label bookkeeping
// ---------------------------------------------------------------------------

struct BlockLabel {
    label: Operand,
    brx_selector: Option<Operand>,
    brx_expected: i32,
    brx_next_addr: u64,
}

// ---------------------------------------------------------------------------
// Facts about emitted operations
// ---------------------------------------------------------------------------

/// Address range that an Ampere bindless constant buffer handle points to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindlessConstantBase {
    /// Low half of the address.
    pub lo: Operand,
    /// High half of the address.
    pub hi: Operand,
    /// Size in bytes.
    pub size: Operand,
}

/// What is known about the operations emitted so far. Queries only look at the
/// operations that were added or changed since the last one.
#[derive(Default)]
struct EmittedFacts {
    /// Number of operations that were already looked at.
    scanned: usize,
    /// Index after the highest `RegisterType::Shadow` register in use.
    next_shadow: i32,
    /// Bases computed in the current basic block, by the first uniform register of
    /// their handle.
    constant_bases: Vec<(i32, BindlessConstantBase)>,
}

impl EmittedFacts {
    fn scan(&mut self, operations: &[IrNode]) {
        for op in operations[self.scanned..]
            .iter()
            .filter_map(IrNode::as_operation)
        {
            for operand in op.dests.iter().chain(&op.sources) {
                if operand.op_type == OperandType::Register {
                    let reg = operand.register();
                    if reg.reg_type == RegisterType::Shadow {
                        self.next_shadow = self.next_shadow.max(reg.index + 1);
                    }
                }
            }
            // Code after a label might be reached without the operations before it, and
            // calls can write any register.
            if matches!(op.inst, Instruction::MARK_LABEL | Instruction::CALL) {
                self.constant_bases.clear();
            }
            self.forget_written_handles(op);
        }
        self.scanned = operations.len();
    }

    /// Makes the next query look at the operations from `index` again.
    fn rescan_from(&mut self, index: usize) {
        self.scanned = self.scanned.min(index);
    }

    fn forget_written_handles(&mut self, op: &Operation) {
        for dest in &op.dests {
            if dest.op_type == OperandType::Register {
                let reg = dest.register();
                if reg.reg_type == RegisterType::Uniform {
                    self.constant_bases
                        .retain(|&(ur, _)| reg.index != ur && reg.index != ur + 1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// EmitterContext
// ---------------------------------------------------------------------------

/// Stateful IR builder used during instruction emission.
pub struct EmitterContext {
    /// Blocks of the function currently being emitted, used to resolve
    /// successor block indices (BRX target chains, sync targets). Mirrors the
    /// C# `EmitterContext`'s access to the current function's blocks.
    func_blocks: Vec<Block>,
    /// Decoded call-target functions by entry address (function type +
    /// assigned id), captured for `CAL` emission -- the program information
    /// the C# `EmitterContext` reads through its `Program` reference.
    call_targets: HashMap<u64, (FunctionType, i32)>,
    /// Shader definitions (stage, topology, etc.).
    pub definitions: ShaderDefinitions,
    /// Translation options (target API, language, flags).
    pub options: TranslationOptions,
    /// Attribute usage info from decode phase (read-only during emission).
    pub attribute_usage: AttributeUsage,
    /// GPU capability accessor (shared with the translation context).
    gpu_accessor: Option<Arc<dyn GpuAccessor>>,
    /// Resource manager for binding allocation (present during emission).
    resource_manager: Option<ResourceManager>,
    /// Whether vertex stages execute as compute.
    pub vertex_as_compute: bool,
    /// Bitmask of clip distances (bits 0..7) that the program writes. If this is the last
    /// vertex stage, the ones that the guest has disabled are set to `0.0` in the end.
    pub clip_distances_written: u8,
    /// Optional epilogue label for Ampere Task/Mesh shaders emulated as compute:
    /// every `EXIT` in main branches here instead of returning early so all
    /// workgroup threads converge before emitting output primitives/tasks.
    pub ampere_mesh_epilogue: Option<Operand>,
    /// Whether this is a non-main function.
    pub is_non_main: bool,
    /// Layer output attribute (set during fixed-func attribute remapping).
    pub layer_output_attribute: i32,
    /// Current basic block being emitted into.
    pub curr_block: Option<Block>,
    /// Index of the current block within the function's block array (the C#
    /// `CurrBlock` reference identity, needed to look up this block's entry
    /// in push-op consumer maps).
    pub curr_block_index: usize,
    /// Current decoded instruction being emitted.
    pub curr_op: InstOp,

    /// Private `u32` `LocalMemory` slot storing `ViewportMask` when emulating
    /// geometry-shader passthrough (`!supports_geometry_shader_passthrough`).
    gp_passthrough_viewport_mask_id: Option<i32>,
    /// Private `u32` `LocalMemory` slot storing `ViewportIndex` when emulating
    /// geometry-shader passthrough.
    gp_passthrough_viewport_index_id: Option<i32>,
    /// Private `u32` `LocalMemory` slot storing `Layer` when emulating
    /// geometry-shader passthrough.
    gp_passthrough_layer_id: Option<i32>,
    /// Private `u32` `LocalMemory` loop-cursor slot used by `prepare_for_return`
    /// when iterating over set bits of an emulated `ViewportMask`.
    gp_passthrough_loop_mask_id: Option<i32>,
    /// `(max_viewports_per_invocation, split_across_invocations)` plan computed
    /// when `gp_passthrough_viewport_mask_id` is allocated.
    gp_passthrough_vp_mask_plan: Option<(i32, bool)>,

    operations: Vec<IrNode>,
    labels: HashMap<u64, BlockLabel>,
    emitted_facts: EmittedFacts,
    /// Mask of the constant buffers that the instructions of the current function name.
    function_constant_banks: Option<u32>,
}

impl Default for EmitterContext {
    fn default() -> Self {
        Self::new()
    }
}

impl EmitterContext {
    /// Creates an empty emitter context.
    #[must_use]
    pub fn new() -> Self {
        Self {
            func_blocks: Vec::new(),
            call_targets: HashMap::new(),
            definitions: ShaderDefinitions::compute(crate::enums::ShaderStage::Compute, 1, 1, 1),
            options: TranslationOptions::default(),
            attribute_usage: AttributeUsage::new(),
            gpu_accessor: None,
            resource_manager: None,
            vertex_as_compute: false,
            clip_distances_written: 0,
            ampere_mesh_epilogue: None,
            is_non_main: false,
            layer_output_attribute: 0,
            curr_block: None,
            curr_block_index: 0,
            curr_op: InstOp::default(),
            gp_passthrough_viewport_mask_id: None,
            gp_passthrough_viewport_index_id: None,
            gp_passthrough_layer_id: None,
            gp_passthrough_loop_mask_id: None,
            gp_passthrough_vp_mask_plan: None,
            operations: Vec::new(),
            labels: HashMap::new(),
            emitted_facts: EmittedFacts::default(),
            function_constant_banks: None,
        }
    }

    /// Returns `true` when geometry-shader passthrough is being emulated in
    /// software because the host lacks `VK_NV_geometry_shader_passthrough`.
    #[must_use]
    pub fn is_emulated_gp_passthrough(&self) -> bool {
        self.definitions.stage == crate::enums::ShaderStage::Geometry
            && self.definitions.gp_passthrough
            && self
                .gpu_accessor
                .as_ref()
                .is_some_and(|g| !g.query_host_supports_geometry_shader_passthrough())
    }

    fn alloc_gp_passthrough_slot(&mut self, name: &str, fallback_id: i32) -> i32 {
        if self.has_resource_manager() {
            self.resource_manager_mut().add_private_u32(name)
        } else {
            fallback_id
        }
    }

    /// Stores `value` into the shadow private variable for `ViewportMask`
    /// during software geometry-shader passthrough emulation.
    pub fn store_gp_passthrough_viewport_mask(&mut self, value: Operand) {
        let id = self.gp_passthrough_viewport_mask_id.unwrap_or_else(|| {
            let new_id = self.alloc_gp_passthrough_slot("gp_passthrough_viewport_mask", 0);
            self.gp_passthrough_viewport_mask_id = Some(new_id);
            if self.has_resource_manager() {
                self.resource_manager_mut()
                    .gp_passthrough_emulated_viewport_mask = true;
            }
            let user_vecs = (self.attribute_usage.passthrough_attributes
                | self.attribute_usage.used_output_attributes)
                .count_ones();
            let plan = self
                .definitions
                .expand_gp_passthrough_viewport_mask_vertices(user_vecs);
            self.gp_passthrough_vp_mask_plan = Some(plan);
            new_id
        });
        self.store_binding(StorageKind::LocalMemory, id, value);
    }

    /// Stores `value` into the shadow private variable for `ViewportIndex`
    /// during software geometry-shader passthrough emulation.
    pub fn store_gp_passthrough_viewport_index(&mut self, value: Operand) {
        let id = self.gp_passthrough_viewport_index_id.unwrap_or_else(|| {
            let new_id = self.alloc_gp_passthrough_slot("gp_passthrough_viewport_index", 1);
            self.gp_passthrough_viewport_index_id = Some(new_id);
            new_id
        });
        self.store_binding(StorageKind::LocalMemory, id, value);
    }

    /// Stores `value` into the shadow private variable for `Layer` during
    /// software geometry-shader passthrough emulation.
    pub fn store_gp_passthrough_layer(&mut self, value: Operand) {
        let id = self.gp_passthrough_layer_id.unwrap_or_else(|| {
            let new_id = self.alloc_gp_passthrough_slot("gp_passthrough_layer", 2);
            self.gp_passthrough_layer_id = Some(new_id);
            new_id
        });
        self.store_binding(StorageKind::LocalMemory, id, value);
    }

    /// Sets the GPU accessor for this context.
    pub fn set_gpu_accessor(&mut self, accessor: Arc<dyn GpuAccessor>) {
        self.gpu_accessor = Some(accessor);
        self.function_constant_banks = None;
    }

    /// Sets the blocks of the function currently being emitted (successor
    /// indices in branch emission resolve against these).
    pub fn set_function_blocks(&mut self, blocks: Vec<Block>) {
        self.func_blocks = blocks;
        self.function_constant_banks = None;
    }

    /// Returns the blocks of the function currently being emitted.
    #[must_use]
    pub fn function_blocks(&self) -> &[Block] {
        &self.func_blocks
    }

    /// Returns the mask given to [`Self::set_function_constant_banks`] for the blocks
    /// of the current function.
    #[must_use]
    pub const fn function_constant_banks(&self) -> Option<u32> {
        self.function_constant_banks
    }

    /// Remembers which constant buffers the instructions of the current function name.
    pub fn set_function_constant_banks(&mut self, banks: u32) {
        self.function_constant_banks = Some(banks);
    }

    /// Sets the decoded call-target table (entry address -> function type +
    /// id) consulted by `CAL` emission.
    pub fn set_call_targets(&mut self, call_targets: HashMap<u64, (FunctionType, i32)>) {
        self.call_targets = call_targets;
    }

    /// Looks up a decoded function by entry address (for `CAL` emission).
    #[must_use]
    pub fn call_target(&self, address: u64) -> Option<(FunctionType, i32)> {
        self.call_targets.get(&address).copied()
    }

    /// Returns a reference to the GPU accessor, or panics if not set.
    ///
    /// # Panics
    ///
    /// Panics if `set_gpu_accessor` has not been called.
    #[must_use]
    pub fn gpu_accessor(&self) -> &dyn GpuAccessor {
        self.gpu_accessor
            .as_deref()
            .expect("GpuAccessor not set on EmitterContext")
    }

    /// Whether the host has native FP16 arithmetic (`false` if accessor is unset).
    #[must_use]
    pub fn supports_shader_float16(&self) -> bool {
        self.gpu_accessor
            .as_ref()
            .is_some_and(|g| g.query_host_supports_shader_float16())
    }

    /// Logs a message through the GPU accessor (no-op if accessor is unset).
    pub fn log(&self, message: &str) {
        if let Some(ref acc) = self.gpu_accessor {
            acc.log(message);
        }
    }

    /// Sets the resource manager for this context (takes ownership).
    pub fn set_resource_manager(&mut self, rm: ResourceManager) {
        self.resource_manager = Some(rm);
    }

    /// Takes the resource manager out of this context (returns ownership).
    pub fn take_resource_manager(&mut self) -> Option<ResourceManager> {
        self.resource_manager.take()
    }

    /// Returns a mutable reference to the resource manager.
    ///
    /// # Panics
    ///
    /// Panics if `set_resource_manager` has not been called.
    pub fn resource_manager_mut(&mut self) -> &mut ResourceManager {
        self.resource_manager
            .as_mut()
            .expect("ResourceManager not set on EmitterContext")
    }

    /// Returns a reference to the resource manager.
    ///
    /// # Panics
    ///
    /// Panics if `set_resource_manager` has not been called.
    #[must_use]
    pub fn resource_manager(&self) -> &ResourceManager {
        self.resource_manager
            .as_ref()
            .expect("ResourceManager not set on EmitterContext")
    }

    /// Returns `true` if a resource manager is available.
    #[must_use]
    pub fn has_resource_manager(&self) -> bool {
        self.resource_manager.is_some()
    }

    /// Returns the number of operations emitted so far.
    #[must_use]
    pub fn operations_count(&self) -> usize {
        self.operations.len()
    }

    /// Returns a read-only slice of emitted operations in `range`.
    #[must_use]
    pub fn operations_slice(&self, range: std::ops::Range<usize>) -> &[IrNode] {
        &self.operations[range]
    }

    /// Returns a mutable slice of emitted operations in `range`.
    pub fn operations_slice_mut(&mut self, range: std::ops::Range<usize>) -> &mut [IrNode] {
        self.emitted_facts.rescan_from(range.start);
        // A base that was computed after one of these writes does not belong to the
        // register anymore if the write is renamed.
        for op in self.operations[range.clone()]
            .iter()
            .filter_map(IrNode::as_operation)
        {
            self.emitted_facts.forget_written_handles(op);
        }
        &mut self.operations[range]
    }

    /// Inserts an operation at `index`.
    pub fn insert_operation(&mut self, index: usize, op: Operation) {
        self.emitted_facts.rescan_from(index);
        self.operations.insert(index, IrNode::Op(op));
    }

    /// Returns a `RegisterType::Shadow` register above all that are in use.
    pub fn next_shadow_register(&mut self) -> Operand {
        self.emitted_facts.scan(&self.operations);
        register(self.emitted_facts.next_shadow, RegisterType::Shadow)
    }

    /// Returns the base of the constant buffer handle in the uniform registers `ur` and
    /// `ur + 1` if it was computed in this basic block and they were not written since.
    pub fn bindless_constant_base(&mut self, ur: i32) -> Option<BindlessConstantBase> {
        self.emitted_facts.scan(&self.operations);
        self.emitted_facts
            .constant_bases
            .iter()
            .find(|&&(handle, _)| handle == ur)
            .map(|&(_, base)| base)
    }

    /// Remembers the base computed from the current value of the handle in `ur`.
    pub fn set_bindless_constant_base(&mut self, ur: i32, base: BindlessConstantBase) {
        self.emitted_facts.scan(&self.operations);
        self.emitted_facts.constant_bases.push((ur, base));
    }

    /// Decodes the current raw opcode into the requested decoder struct.
    ///
    /// All decoder structs are newtype wrappers around `u64`; this simply
    /// constructs one from the current opcode word.
    ///
    /// # Safety
    ///
    /// `T` must be a `#[repr(transparent)]` newtype over `u64`.
    #[inline]
    #[must_use]
    #[allow(unsafe_code)]
    pub unsafe fn get_op<T: Copy>(&self) -> T {
        debug_assert!(
            core::mem::size_of::<T>() == core::mem::size_of::<u64>(),
            "get_op: T must be exactly 8 bytes"
        );
        // SAFETY: caller guarantees T is a #[repr(transparent)] u64 newtype.
        unsafe { core::mem::transmute_copy::<u64, T>(&self.curr_op.raw_op_code) }
    }

    // -- Core Add methods ---------------------------------------------------

    /// Emits an operation with an optional single destination.
    pub fn add(
        &mut self,
        inst: Instruction,
        dest: Option<Operand>,
        sources: &[Operand],
    ) -> Option<Operand> {
        let op = Operation::with_dest(inst, dest, sources.to_vec());
        self.operations.push(IrNode::Op(op));
        dest
    }

    /// Emits an operation with a storage kind.
    pub fn add_with_storage(
        &mut self,
        inst: Instruction,
        storage_kind: StorageKind,
        dest: Option<Operand>,
        sources: &[Operand],
    ) -> Option<Operand> {
        let op = Operation::with_storage(inst, storage_kind, dest, sources.to_vec());
        self.operations.push(IrNode::Op(op));
        dest
    }

    /// Emits an operation with dual destinations.
    pub fn add_dual(
        &mut self,
        inst: Instruction,
        dest0: Operand,
        dest1: Operand,
        sources: &[Operand],
    ) -> (Operand, Operand) {
        let op = Operation::new(inst, 0, vec![dest0, dest1], sources.to_vec());
        self.operations.push(IrNode::Op(op));
        (dest0, dest1)
    }

    /// Appends a raw operation.
    pub fn add_operation(&mut self, op: Operation) {
        self.operations.push(IrNode::Op(op));
    }

    /// Marks a label at the current position.
    pub fn mark_label(&mut self, lbl: Operand) {
        self.add(Instruction::MARK_LABEL, Some(lbl), &[]);
    }

    /// Gets or creates a label for the given address.
    pub fn get_label(&mut self, address: u64) -> Operand {
        self.ensure_block_label(address).label
    }

    /// Sets a BRX (indexed branch) target for the given address.
    pub fn set_brx_target(
        &mut self,
        address: u64,
        selector: Operand,
        target_value: i32,
        next_target_address: u64,
    ) {
        let bl = self.ensure_block_label(address);
        bl.brx_selector = Some(selector);
        bl.brx_expected = target_value;
        bl.brx_next_addr = next_target_address;
    }

    /// Enters a basic block (emits its label, handles BRX targets).
    pub fn enter_block(&mut self, address: u64) {
        let bl_label = self.ensure_block_label(address).label;

        let brx_sel = self.labels.get(&address).and_then(|bl| bl.brx_selector);
        let brx_expected = self.labels.get(&address).map_or(0, |bl| bl.brx_expected);
        let brx_next = self.labels.get(&address).map_or(0, |bl| bl.brx_next_addr);

        self.mark_label(bl_label);

        if let Some(selector) = brx_sel {
            let next_label = self.get_label(brx_next);
            let cmp = self.i_compare_equal(selector, const_val(brx_expected));
            self.branch_if_false(next_label, cmp);
        }
    }

    /// Returns all emitted operations.
    #[must_use]
    pub fn get_operations(mut self) -> Vec<IrNode> {
        if !self.is_non_main {
            let mut init_ops: Vec<IrNode> = Vec::new();
            // Default `ViewportMask` to bit 0 (viewport 0) so paths that never
            // write `ViewportMask` still emit to viewport 0, while paths that
            // store `0` truly cull the primitive.
            if let Some(id) = self.gp_passthrough_viewport_mask_id {
                init_ops.push(IrNode::Op(Operation::with_storage(
                    Instruction::STORE,
                    StorageKind::LocalMemory,
                    None,
                    vec![const_val(id), const_val(1)],
                )));
            }
            if let Some(id) = self.gp_passthrough_viewport_index_id {
                init_ops.push(IrNode::Op(Operation::with_storage(
                    Instruction::STORE,
                    StorageKind::LocalMemory,
                    None,
                    vec![const_val(id), const_val(0)],
                )));
            }
            if let Some(id) = self.gp_passthrough_layer_id {
                init_ops.push(IrNode::Op(Operation::with_storage(
                    Instruction::STORE,
                    StorageKind::LocalMemory,
                    None,
                    vec![const_val(id), const_val(0)],
                )));
            }
            if !init_ops.is_empty() {
                init_ops.append(&mut self.operations);
                return init_ops;
            }
        }
        self.operations
    }

    /// Resolves a block index to its start address.
    ///
    /// Looks up the block in the current function's block list. Returns 0 if
    /// not found (blocks not available).
    #[must_use]
    pub fn get_block_address(&self, block_index: usize) -> u64 {
        self.func_blocks.get(block_index).map_or(0, |b| b.address)
    }

    /// Returns the predecessor count of a block by index.
    #[must_use]
    pub fn get_block_predecessor_count(&self, block_index: usize) -> usize {
        self.func_blocks
            .get(block_index)
            .map_or(0, |b| b.predecessors.len())
    }

    /// Returns the sync targets for a block by index.
    #[must_use]
    pub fn get_block_sync_targets(
        &self,
        block_index: usize,
    ) -> std::collections::HashMap<u64, crate::decoders::block::SyncTarget> {
        self.func_blocks
            .get(block_index)
            .map_or_else(std::collections::HashMap::new, |b| b.sync_targets.clone())
    }

    /// Returns the push operation identified by a sync target's owning block
    /// and push-op index (the C# `SyncTarget.PushOpInfo.Op`).
    ///
    /// # Panics
    ///
    /// Panics when the block or push-op index is out of range; sync targets
    /// only reference push ops recorded by the decoder.
    #[must_use]
    pub fn get_push_op(&self, block_index: usize, push_op_index: usize) -> InstOp {
        self.func_blocks[block_index].push_op_codes[push_op_index].op
    }

    /// Returns the shared consumer local a push op assigned to `consumer`
    /// (the C# `PushOpInfo.Consumers[block]`).
    #[must_use]
    pub fn get_push_op_consumer_local(
        &self,
        block_index: usize,
        push_op_index: usize,
        consumer: usize,
    ) -> Option<Operand> {
        self.func_blocks[block_index].push_op_codes[push_op_index]
            .consumers
            .get(&consumer)
            .copied()
    }

    fn ensure_block_label(&mut self, address: u64) -> &mut BlockLabel {
        self.labels.entry(address).or_insert_with(|| BlockLabel {
            label: label(),
            brx_selector: None,
            brx_expected: 0,
            brx_next_addr: 0,
        })
    }

    // =======================================================================
    // Builder methods (from EmitterContextInsts.cs)
    // =======================================================================

    // -- Atomic operations --------------------------------------------------

    /// Atomic add (storage-kind variant).
    pub fn atomic_add_sk(
        &mut self,
        sk: StorageKind,
        a: Operand,
        b: Operand,
        c: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::ATOMIC_ADD, sk, Some(d), &[a, b, c]);
        d
    }

    /// Atomic add (binding variant).
    pub fn atomic_add(
        &mut self,
        sk: StorageKind,
        binding: i32,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(
            Instruction::ATOMIC_ADD,
            sk,
            Some(d),
            &[const_val(binding), e0, e1, value],
        );
        d
    }

    // -- Barrier / sync -----------------------------------------------------

    /// Full execution barrier.
    pub fn barrier(&mut self) -> Option<Operand> {
        self.add(Instruction::BARRIER, None, &[])
    }

    /// Group memory barrier.
    pub fn group_memory_barrier(&mut self) -> Option<Operand> {
        self.add(Instruction::GROUP_MEMORY_BARRIER, None, &[])
    }

    /// Device-scope memory barrier.
    pub fn memory_barrier(&mut self) -> Option<Operand> {
        self.add(Instruction::MEMORY_BARRIER, None, &[])
    }

    /// Subgroup execution and shared-memory barrier (for warp-collective
    /// shared-memory reads such as Ampere `LDSM`).
    ///
    /// Lowers to a subgroup-scoped `OpControlBarrier(Subgroup, Workgroup,
    /// WorkgroupMemory | AcquireRelease)` so it remains safe and is never
    /// stripped on hosts without workgroup-divergent barrier support (Intel).
    pub fn subgroup_barrier(&mut self) {
        self.add(Instruction::SUBGROUP_BARRIER, None, &[]);
    }

    // -- Bitwise ------------------------------------------------------------

    /// Population count.
    pub fn bit_count(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::BIT_COUNT, Some(d), &[a]);
        d
    }

    /// Signed bit-field extract.
    pub fn bitfield_extract_s32(&mut self, a: Operand, b: Operand, c: Operand) -> Operand {
        let d = local();
        self.add(Instruction::BITFIELD_EXTRACT_S32, Some(d), &[a, b, c]);
        d
    }

    /// Unsigned bit-field extract.
    pub fn bitfield_extract_u32(&mut self, a: Operand, b: Operand, c: Operand) -> Operand {
        let d = local();
        self.add(Instruction::BITFIELD_EXTRACT_U32, Some(d), &[a, b, c]);
        d
    }

    /// Bit-field insert.
    pub fn bitfield_insert(&mut self, a: Operand, b: Operand, c: Operand, d: Operand) -> Operand {
        let dest = local();
        self.add(Instruction::BITFIELD_INSERT, Some(dest), &[a, b, c, d]);
        dest
    }

    /// Bit-field reverse.
    pub fn bitfield_reverse(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::BITFIELD_REVERSE, Some(d), &[a]);
        d
    }

    /// Bitwise AND.
    pub fn bitwise_and(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::BITWISE_AND, Some(d), &[a, b]);
        d
    }

    /// Bitwise exclusive OR.
    pub fn bitwise_exclusive_or(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::BITWISE_EXCLUSIVE_OR, Some(d), &[a, b]);
        d
    }

    /// Bitwise NOT.
    pub fn bitwise_not(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::BITWISE_NOT, Some(d), &[a]);
        d
    }

    /// Conditional bitwise NOT (inverts only if `invert` is true).
    pub fn bitwise_not_cond(&mut self, a: Operand, invert: bool) -> Operand {
        if invert { self.bitwise_not(a) } else { a }
    }

    /// Bitwise OR.
    pub fn bitwise_or(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::BITWISE_OR, Some(d), &[a, b]);
        d
    }

    // -- Control flow -------------------------------------------------------

    /// Unconditional branch.
    pub fn branch(&mut self, lbl: Operand) -> Option<Operand> {
        self.add(Instruction::BRANCH, Some(lbl), &[])
    }

    /// Branch if operand is false.
    pub fn branch_if_false(&mut self, lbl: Operand, cond: Operand) -> Option<Operand> {
        self.add(Instruction::BRANCH_IF_FALSE, Some(lbl), &[cond])
    }

    /// Branch if operand is true.
    pub fn branch_if_true(&mut self, lbl: Operand, cond: Operand) -> Option<Operand> {
        self.add(Instruction::BRANCH_IF_TRUE, Some(lbl), &[cond])
    }

    /// Function call.
    pub fn call(&mut self, func_id: i32, returns: bool, args: &[Operand]) -> Option<Operand> {
        let mut srcs = vec![const_val(func_id)];
        srcs.extend_from_slice(args);
        let dest = if returns { Some(local()) } else { None };
        self.add(Instruction::CALL, dest, &srcs)
    }

    /// Return (void).
    pub fn return_void(&mut self) {
        self.add(Instruction::RETURN, None, &[]);
    }

    /// Return with a value.
    pub fn return_val(&mut self, value: Operand) {
        self.add(Instruction::RETURN, None, &[value]);
    }

    // -- Select / copy ------------------------------------------------------

    /// Ternary select: `cond ? b : c`.
    pub fn conditional_select(&mut self, cond: Operand, b: Operand, c: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONDITIONAL_SELECT, Some(d), &[cond, b, c]);
        d
    }

    /// Copy value into a new local.
    pub fn copy(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COPY, Some(d), &[a]);
        d
    }

    /// Copy value into an existing destination.
    pub fn copy_to(&mut self, dest: Operand, a: Operand) {
        if dest.op_type == OperandType::Constant {
            return;
        }
        self.add(Instruction::COPY, Some(dest), &[a]);
    }

    /// Discard fragment.
    pub fn discard(&mut self) -> Option<Operand> {
        self.add(Instruction::DISCARD, None, &[])
    }

    /// Discard fragment on a path that other fragments of the quad may skip.
    ///
    /// Demotes to a helper invocation when the host can, so the derivatives and
    /// implicit LODs of the rest of the quad stay defined. The demoted fragment
    /// then runs the code that follows, which must be valid for it to execute.
    pub fn discard_conditional(&mut self) -> Option<Operand> {
        let can_demote = self.options.target_language == TargetLanguage::Spirv
            && self
                .gpu_accessor
                .as_deref()
                .is_some_and(GpuAccessor::query_host_supports_demote_to_helper_invocation);
        if can_demote {
            self.add(Instruction::DEMOTE, None, &[])
        } else {
            self.discard()
        }
    }

    // -- Geometry -----------------------------------------------------------

    /// Emit vertex.
    pub fn emit_vertex(&mut self) -> Option<Operand> {
        self.add(Instruction::EMIT_VERTEX, None, &[])
    }

    /// End primitive.
    pub fn end_primitive(&mut self) -> Option<Operand> {
        self.add(Instruction::END_PRIMITIVE, None, &[])
    }

    // -- Find bits ----------------------------------------------------------

    /// Find least-significant bit.
    pub fn find_lsb(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::FIND_LSB, Some(d), &[a]);
        d
    }

    /// Find most-significant bit (signed).
    pub fn find_msb_s32(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::FIND_MSB_S32, Some(d), &[a]);
        d
    }

    /// Find most-significant bit (unsigned).
    pub fn find_msb_u32(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::FIND_MSB_U32, Some(d), &[a]);
        d
    }

    // -- Integer arithmetic -------------------------------------------------

    /// Integer absolute value.
    pub fn i_absolute(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::ABSOLUTE, Some(d), &[a]);
        d
    }

    /// Conditional integer absolute value.
    pub fn i_absolute_cond(&mut self, a: Operand, abs: bool) -> Operand {
        if abs { self.i_absolute(a) } else { a }
    }

    /// Integer abs+neg combo.
    pub fn i_abs_neg(&mut self, a: Operand, abs: bool, neg: bool) -> Operand {
        let val = self.i_absolute_cond(a, abs);
        self.i_negate_cond(val, neg)
    }

    /// Integer add.
    pub fn i_add(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::ADD, Some(d), &[a, b]);
        d
    }

    /// Signed integer clamp.
    pub fn i_clamp_s32(&mut self, a: Operand, lo: Operand, hi: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CLAMP, Some(d), &[a, lo, hi]);
        d
    }

    /// Unsigned integer clamp.
    pub fn i_clamp_u32(&mut self, a: Operand, lo: Operand, hi: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CLAMP_U32, Some(d), &[a, lo, hi]);
        d
    }

    /// Integer compare equal.
    pub fn i_compare_equal(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_EQUAL, Some(d), &[a, b]);
        d
    }

    /// Integer compare greater (signed).
    pub fn i_compare_greater(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_GREATER, Some(d), &[a, b]);
        d
    }

    /// Integer compare greater or equal (signed).
    pub fn i_compare_greater_or_equal(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_GREATER_OR_EQUAL, Some(d), &[a, b]);
        d
    }

    /// Integer compare greater or equal (unsigned).
    pub fn i_compare_greater_or_equal_unsigned(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_GREATER_OR_EQUAL_U32, Some(d), &[a, b]);
        d
    }

    /// Integer compare greater (unsigned).
    pub fn i_compare_greater_unsigned(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_GREATER_U32, Some(d), &[a, b]);
        d
    }

    /// Integer compare less (signed).
    pub fn i_compare_less(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_LESS, Some(d), &[a, b]);
        d
    }

    /// Integer compare less or equal (signed).
    pub fn i_compare_less_or_equal(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_LESS_OR_EQUAL, Some(d), &[a, b]);
        d
    }

    /// Integer compare less or equal (unsigned).
    pub fn i_compare_less_or_equal_unsigned(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_LESS_OR_EQUAL_U32, Some(d), &[a, b]);
        d
    }

    /// Integer compare less (unsigned).
    pub fn i_compare_less_unsigned(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_LESS_U32, Some(d), &[a, b]);
        d
    }

    /// Integer compare not equal.
    pub fn i_compare_not_equal(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::COMPARE_NOT_EQUAL, Some(d), &[a, b]);
        d
    }

    /// Integer maximum (signed).
    pub fn i_maximum_s32(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::MAXIMUM, Some(d), &[a, b]);
        d
    }

    /// Integer maximum (unsigned).
    pub fn i_maximum_u32(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::MAXIMUM_U32, Some(d), &[a, b]);
        d
    }

    /// Integer minimum (signed).
    pub fn i_minimum_s32(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::MINIMUM, Some(d), &[a, b]);
        d
    }

    /// Integer minimum (unsigned).
    pub fn i_minimum_u32(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::MINIMUM_U32, Some(d), &[a, b]);
        d
    }

    /// Integer multiply.
    pub fn i_multiply(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::MULTIPLY, Some(d), &[a, b]);
        d
    }

    /// Multiply high (signed).
    pub fn multiply_high_s32(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::MULTIPLY_HIGH_S32, Some(d), &[a, b]);
        d
    }

    /// Multiply high (unsigned).
    pub fn multiply_high_u32(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::MULTIPLY_HIGH_U32, Some(d), &[a, b]);
        d
    }

    /// Integer negate.
    pub fn i_negate(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::NEGATE, Some(d), &[a]);
        d
    }

    /// Conditional integer negate.
    pub fn i_negate_cond(&mut self, a: Operand, neg: bool) -> Operand {
        if neg { self.i_negate(a) } else { a }
    }

    /// Integer subtract.
    pub fn i_subtract(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::SUBTRACT, Some(d), &[a, b]);
        d
    }

    // -- Shift --------------------------------------------------------------

    /// Shift left.
    pub fn shift_left(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::SHIFT_LEFT, Some(d), &[a, b]);
        d
    }

    /// Arithmetic shift right (signed).
    pub fn shift_right_s32(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::SHIFT_RIGHT_S32, Some(d), &[a, b]);
        d
    }

    /// Logical shift right (unsigned).
    pub fn shift_right_u32(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::SHIFT_RIGHT_U32, Some(d), &[a, b]);
        d
    }

    // -- Conversion ---------------------------------------------------------

    /// Convert signed 32 to float 32.
    pub fn i_convert_s32_to_fp32(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_S32_TO_FP32, Some(d), &[a]);
        d
    }

    /// Convert unsigned 32 to float 32.
    pub fn i_convert_u32_to_fp32(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_U32_TO_FP32, Some(d), &[a]);
        d
    }

    /// Convert signed 32 to float 64.
    pub fn i_convert_s32_to_fp64(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_S32_TO_FP64, Some(d), &[a]);
        d
    }

    /// Convert unsigned 32 to float 64.
    pub fn i_convert_u32_to_fp64(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_U32_TO_FP64, Some(d), &[a]);
        d
    }

    /// Convert float 32 to signed 32.
    pub fn fp32_convert_to_s32(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_FP32_TO_S32, Some(d), &[a]);
        d
    }

    /// Convert float 32 to unsigned 32.
    pub fn fp32_convert_to_u32(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_FP32_TO_U32, Some(d), &[a]);
        d
    }

    /// Convert float 64 to signed 32.
    pub fn fp64_convert_to_s32(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_FP64_TO_S32, Some(d), &[a]);
        d
    }

    /// Convert float 64 to unsigned 32.
    pub fn fp64_convert_to_u32(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_FP64_TO_U32, Some(d), &[a]);
        d
    }

    /// Convert float 32 to float 64.
    pub fn fp32_convert_to_fp64(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_FP32_TO_FP64, Some(d), &[a]);
        d
    }

    /// Convert float 64 to float 32.
    pub fn fp64_convert_to_fp32(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::CONVERT_FP64_TO_FP32, Some(d), &[a]);
        d
    }

    // -- Floating-point arithmetic ------------------------------------------

    /// FP absolute value.
    pub fn fp_absolute(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::ABSOLUTE, Some(d), &[a]);
        d
    }

    /// Conditional FP absolute.
    pub fn fp_absolute_cond(&mut self, a: Operand, abs: bool, fp_type: Instruction) -> Operand {
        if abs { self.fp_absolute(a, fp_type) } else { a }
    }

    /// FP abs + neg combo.
    pub fn fp_abs_neg(
        &mut self,
        a: Operand,
        abs: bool,
        neg: bool,
        fp_type: Instruction,
    ) -> Operand {
        let r = self.fp_absolute_cond(a, abs, fp_type);
        self.fp_negate_cond(r, neg, fp_type)
    }

    /// FP add.
    pub fn fp_add(&mut self, a: Operand, b: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::ADD, Some(d), &[a, b]);
        d
    }

    /// FP ceiling.
    pub fn fp_ceiling(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::CEILING, Some(d), &[a]);
        d
    }

    /// FP compare equal.
    pub fn fp_compare_equal(&mut self, a: Operand, b: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::COMPARE_EQUAL, Some(d), &[a, b]);
        d
    }

    /// FP compare less.
    pub fn fp_compare_less(&mut self, a: Operand, b: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::COMPARE_LESS, Some(d), &[a, b]);
        d
    }

    /// FP cosine.
    pub fn fp_cosine(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::FP32 | Instruction::COSINE, Some(d), &[a]);
        d
    }

    /// FP divide.
    pub fn fp_divide(&mut self, a: Operand, b: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::DIVIDE, Some(d), &[a, b]);
        d
    }

    /// FP exponential base-2.
    pub fn fp_exponent_b2(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::FP32 | Instruction::EXPONENT_B2, Some(d), &[a]);
        d
    }

    /// FP floor.
    pub fn fp_floor(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::FLOOR, Some(d), &[a]);
        d
    }

    /// FP fused multiply-add.
    pub fn fp_fused_multiply_add(
        &mut self,
        a: Operand,
        b: Operand,
        c: Operand,
        fp_type: Instruction,
    ) -> Operand {
        let d = local();
        self.add(
            fp_type | Instruction::FUSED_MULTIPLY_ADD,
            Some(d),
            &[a, b, c],
        );
        d
    }

    /// FP logarithm base-2.
    pub fn fp_logarithm_b2(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::FP32 | Instruction::LOGARITHM_B2, Some(d), &[a]);
        d
    }

    /// FP maximum.
    pub fn fp_maximum(&mut self, a: Operand, b: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::MAXIMUM, Some(d), &[a, b]);
        d
    }

    /// FP minimum.
    pub fn fp_minimum(&mut self, a: Operand, b: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::MINIMUM, Some(d), &[a, b]);
        d
    }

    /// FP modulo.
    pub fn fp_modulo(&mut self, a: Operand, b: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::MODULO, Some(d), &[a, b]);
        d
    }

    /// FP multiply.
    pub fn fp_multiply(&mut self, a: Operand, b: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::MULTIPLY, Some(d), &[a, b]);
        d
    }

    /// FP negate.
    pub fn fp_negate(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::NEGATE, Some(d), &[a]);
        d
    }

    /// Conditional FP negate.
    pub fn fp_negate_cond(&mut self, a: Operand, neg: bool, fp_type: Instruction) -> Operand {
        if neg { self.fp_negate(a, fp_type) } else { a }
    }

    /// FP reciprocal (1/a).
    pub fn fp_reciprocal(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        let one = if fp_type == Instruction::FP64 {
            self.pack_double_2x32_literal(1.0)
        } else {
            const_f(1.0)
        };
        self.fp_divide(one, a, fp_type)
    }

    /// FP reciprocal square root.
    pub fn fp_reciprocal_square_root(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::RECIPROCAL_SQUARE_ROOT, Some(d), &[a]);
        d
    }

    /// FP round to nearest.
    pub fn fp_round(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::ROUND, Some(d), &[a]);
        d
    }

    /// FP saturate (clamp to `[0,1]`).
    pub fn fp_saturate(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        if fp_type == Instruction::FP64 {
            let zero = self.pack_double_2x32_literal(0.0);
            let one = self.pack_double_2x32_literal(1.0);
            let d = local();
            self.add(fp_type | Instruction::CLAMP, Some(d), &[a, zero, one]);
            d
        } else {
            let d = local();
            self.add(
                fp_type | Instruction::CLAMP,
                Some(d),
                &[a, const_f(0.0), const_f(1.0)],
            );
            d
        }
    }

    /// Conditional FP saturate.
    pub fn fp_saturate_cond(&mut self, a: Operand, sat: bool, fp_type: Instruction) -> Operand {
        if sat { self.fp_saturate(a, fp_type) } else { a }
    }

    /// FP sine.
    pub fn fp_sine(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::FP32 | Instruction::SINE, Some(d), &[a]);
        d
    }

    /// FP square root.
    pub fn fp_square_root(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::FP32 | Instruction::SQUARE_ROOT, Some(d), &[a]);
        d
    }

    /// FP hyperbolic tangent (`tanh(a)`), lowered via clamped `exp2` so all
    /// SPIR-V / GLSL backends support it natively without new IR opcodes.
    pub fn fp_hyperbolic_tangent(&mut self, a: Operand) -> Operand {
        // tanh(x) = (exp2(2*log2(e)*x) - 1) / (exp2(2*log2(e)*x) + 1), clamped at |x| <= 9.0.
        let lo_clamped = self.fp_maximum(a, const_f(-9.0), Instruction::FP32);
        let clamped = self.fp_minimum(lo_clamped, const_f(9.0), Instruction::FP32);
        let scaled = self.fp_multiply(
            clamped,
            const_f(2.0 * core::f32::consts::LOG2_E),
            Instruction::FP32,
        );
        let e2x = self.fp_exponent_b2(scaled);
        let num = self.fp_subtract(e2x, const_f(1.0), Instruction::FP32);
        let den = self.fp_add(e2x, const_f(1.0), Instruction::FP32);
        self.fp_divide(num, den, Instruction::FP32)
    }

    /// FP subtract.
    pub fn fp_subtract(&mut self, a: Operand, b: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::SUBTRACT, Some(d), &[a, b]);
        d
    }

    /// FP truncate.
    pub fn fp_truncate(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::TRUNCATE, Some(d), &[a]);
        d
    }

    /// FP swizzle add.
    pub fn fp_swizzle_add(&mut self, a: Operand, b: Operand, mask: i32) -> Operand {
        let d = local();
        self.add(Instruction::SWIZZLE_ADD, Some(d), &[a, b, const_val(mask)]);
        d
    }

    /// Is NaN check.
    pub fn is_nan(&mut self, a: Operand, fp_type: Instruction) -> Operand {
        let d = local();
        self.add(fp_type | Instruction::IS_NAN, Some(d), &[a]);
        d
    }

    // -- Fragment shader interlock ------------------------------------------

    /// Begin fragment shader interlock.
    pub fn fsi_begin(&mut self) {
        self.add(Instruction::FSI_BEGIN, None, &[]);
    }

    /// End fragment shader interlock.
    pub fn fsi_end(&mut self) {
        self.add(Instruction::FSI_END, None, &[]);
    }

    // -- Pack/unpack --------------------------------------------------------

    /// Pack two 32-bit words into a double.
    pub fn pack_double_2x32(&mut self, lo: Operand, hi: Operand) -> Operand {
        let d = local();
        self.add(Instruction::PACK_DOUBLE_2X32, Some(d), &[lo, hi]);
        d
    }

    /// Pack a double literal.
    #[allow(clippy::cast_possible_wrap)]
    pub fn pack_double_2x32_literal(&mut self, value: f64) -> Operand {
        let bits = value.to_bits();
        self.pack_double_2x32(const_val(bits as i32), const_val((bits >> 32) as i32))
    }

    /// Pack two FP16 values from FP32.
    pub fn pack_half_2x16(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::PACK_HALF_2X16, Some(d), &[a, b]);
        d
    }

    /// Adds two packed FP16 pairs.
    pub fn half2_add(&mut self, a: Operand, b: Operand, flags: Half2Flags) -> Operand {
        let d = local();
        let flags = const_val(flags.bits() as i32);
        self.add(Instruction::HALF2_ADD, Some(d), &[a, b, flags]);
        d
    }

    /// Multiplies two packed FP16 pairs.
    pub fn half2_mul(&mut self, a: Operand, b: Operand, flags: Half2Flags) -> Operand {
        let d = local();
        let flags = const_val(flags.bits() as i32);
        self.add(Instruction::HALF2_MUL, Some(d), &[a, b, flags]);
        d
    }

    /// Fused multiply-add of three packed FP16 pairs.
    pub fn half2_fma(&mut self, a: Operand, b: Operand, c: Operand, flags: Half2Flags) -> Operand {
        let d = local();
        let flags = const_val(flags.bits() as i32);
        self.add(Instruction::HALF2_FMA, Some(d), &[a, b, c, flags]);
        d
    }

    /// Unpack high 32 bits of a double.
    pub fn unpack_double_2x32_high(&mut self, a: Operand) -> Operand {
        let d = local();
        let op = Operation::with_index(Instruction::UNPACK_DOUBLE_2X32, 1, Some(d), vec![a]);
        self.add_operation(op);
        d
    }

    /// Unpack low 32 bits of a double.
    pub fn unpack_double_2x32_low(&mut self, a: Operand) -> Operand {
        let d = local();
        let op = Operation::with_index(Instruction::UNPACK_DOUBLE_2X32, 0, Some(d), vec![a]);
        self.add_operation(op);
        d
    }

    /// Unpack high FP16 from a packed half2.
    pub fn unpack_half_2x16_high(&mut self, a: Operand) -> Operand {
        let d = local();
        let op = Operation::with_index(Instruction::UNPACK_HALF_2X16, 1, Some(d), vec![a]);
        self.add_operation(op);
        d
    }

    /// Unpack low FP16 from a packed half2.
    pub fn unpack_half_2x16_low(&mut self, a: Operand) -> Operand {
        let d = local();
        let op = Operation::with_index(Instruction::UNPACK_HALF_2X16, 0, Some(d), vec![a]);
        self.add_operation(op);
        d
    }

    // -- Load / store -------------------------------------------------------

    /// Generic load with two element operands.
    pub fn load_2(&mut self, sk: StorageKind, e0: Operand, e1: Operand) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::LOAD, sk, Some(d), &[e0, e1]);
        d
    }

    /// Architecturally read-only global constant-cache load (Ampere `cx[UR]`).
    ///
    /// Sets `index = 1` on the `GlobalMemory` load so `GlobalToStorage` tags
    /// the BDA fallback helper as `BdaGlobalConstLoad32` for workgroup
    /// uniformity analysis.
    pub fn load_global_const(&mut self, lo: Operand, hi: Operand) -> Operand {
        let d = local();
        let mut op = Operation::with_storage(
            Instruction::LOAD,
            StorageKind::GlobalMemory,
            Some(d),
            vec![lo, hi],
        );
        op.index = 1;
        self.add_operation(op);
        d
    }

    /// Load from binding.
    pub fn load_binding(&mut self, sk: StorageKind, binding: i32) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::LOAD, sk, Some(d), &[const_val(binding)]);
        d
    }

    /// Load from binding with one index.
    pub fn load_binding_1(&mut self, sk: StorageKind, binding: i32, e0: Operand) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::LOAD, sk, Some(d), &[const_val(binding), e0]);
        d
    }

    /// Load from binding with two indices.
    pub fn load_binding_2(
        &mut self,
        sk: StorageKind,
        binding: i32,
        e0: Operand,
        e1: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(
            Instruction::LOAD,
            sk,
            Some(d),
            &[const_val(binding), e0, e1],
        );
        d
    }

    /// Load from binding with three indices.
    pub fn load_binding_3(
        &mut self,
        sk: StorageKind,
        binding: i32,
        e0: Operand,
        e1: Operand,
        e2: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(
            Instruction::LOAD,
            sk,
            Some(d),
            &[const_val(binding), e0, e1, e2],
        );
        d
    }

    /// Store with element operands.
    pub fn store_3(&mut self, sk: StorageKind, e0: Operand, e1: Operand, value: Operand) {
        self.add_with_storage(Instruction::STORE, sk, None, &[e0, e1, value]);
    }

    /// Store to binding.
    pub fn store_binding(&mut self, sk: StorageKind, binding: i32, value: Operand) {
        self.add_with_storage(Instruction::STORE, sk, None, &[const_val(binding), value]);
    }

    /// Store to binding with one index.
    pub fn store_binding_1(&mut self, sk: StorageKind, binding: i32, e0: Operand, value: Operand) {
        self.add_with_storage(
            Instruction::STORE,
            sk,
            None,
            &[const_val(binding), e0, value],
        );
    }

    /// Store to binding with two indices.
    pub fn store_binding_2(
        &mut self,
        sk: StorageKind,
        binding: i32,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) {
        self.add_with_storage(
            Instruction::STORE,
            sk,
            None,
            &[const_val(binding), e0, e1, value],
        );
    }

    // -- Warp operations ----------------------------------------------------

    /// Ballot (one result component).
    pub fn ballot(&mut self, a: Operand, index: i32) -> Operand {
        let d = local();
        let op = Operation::with_index(Instruction::BALLOT, index, Some(d), vec![a]);
        self.add_operation(op);
        d
    }

    /// Warp shuffle.
    pub fn shuffle(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::SHUFFLE, Some(d), &[a, b]);
        d
    }

    /// Warp shuffle with validity flag (dual dest).
    pub fn shuffle_valid(&mut self, a: Operand, b: Operand, c: Operand) -> (Operand, Operand) {
        self.add_dual(Instruction::SHUFFLE, local(), local(), &[a, b, c])
    }

    /// Warp shuffle down.
    pub fn shuffle_down(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::SHUFFLE_DOWN, Some(d), &[a, b]);
        d
    }

    /// Warp shuffle down with validity flag.
    pub fn shuffle_down_valid(&mut self, a: Operand, b: Operand, c: Operand) -> (Operand, Operand) {
        self.add_dual(Instruction::SHUFFLE_DOWN, local(), local(), &[a, b, c])
    }

    /// Warp shuffle up.
    pub fn shuffle_up(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::SHUFFLE_UP, Some(d), &[a, b]);
        d
    }

    /// Warp shuffle up with validity flag.
    pub fn shuffle_up_valid(&mut self, a: Operand, b: Operand, c: Operand) -> (Operand, Operand) {
        self.add_dual(Instruction::SHUFFLE_UP, local(), local(), &[a, b, c])
    }

    /// Warp shuffle xor.
    pub fn shuffle_xor(&mut self, a: Operand, b: Operand) -> Operand {
        let d = local();
        self.add(Instruction::SHUFFLE_XOR, Some(d), &[a, b]);
        d
    }

    /// Warp shuffle xor with validity flag.
    pub fn shuffle_xor_valid(&mut self, a: Operand, b: Operand, c: Operand) -> (Operand, Operand) {
        self.add_dual(Instruction::SHUFFLE_XOR, local(), local(), &[a, b, c])
    }

    /// Subgroup quad broadcast from constant quad lane `0..=3`.
    pub fn shuffle_quad_broadcast(&mut self, a: Operand, quad_lane: Operand) -> Operand {
        let d = local();
        self.add(
            Instruction::SHUFFLE_QUAD_BROADCAST,
            Some(d),
            &[a, quad_lane],
        );
        d
    }

    /// Combines the values of all active lanes of the subgroup with `inst`, which is an
    /// addition, a minimum, a maximum or a bitwise operation on integers.
    pub fn subgroup_reduce(&mut self, inst: Instruction, a: Operand) -> Operand {
        let d = local();
        let index = inst.opcode() as i32;
        let op = Operation::with_index(Instruction::SUBGROUP_REDUCE, index, Some(d), vec![a]);
        self.add_operation(op);
        d
    }

    /// Vote all.
    pub fn vote_all(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::VOTE_ALL, Some(d), &[a]);
        d
    }

    /// Vote all equal.
    pub fn vote_all_equal(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::VOTE_ALL_EQUAL, Some(d), &[a]);
        d
    }

    /// Vote any.
    pub fn vote_any(&mut self, a: Operand) -> Operand {
        let d = local();
        self.add(Instruction::VOTE_ANY, Some(d), &[a]);
        d
    }

    // -- Additional atomic operations (memory emitter) ----------------------

    /// Atomic bitwise AND.
    pub fn atomic_and(
        &mut self,
        sk: StorageKind,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::ATOMIC_AND, sk, Some(d), &[e0, e1, value]);
        d
    }

    /// Atomic compare-and-swap. Stores `value` if the memory contains `compare`.
    pub fn atomic_compare_and_swap(
        &mut self,
        sk: StorageKind,
        e0: Operand,
        e1: Operand,
        compare: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(
            Instruction::ATOMIC_COMPARE_AND_SWAP,
            sk,
            Some(d),
            &[e0, e1, compare, value],
        );
        d
    }

    /// Atomic signed maximum.
    pub fn atomic_max_s32(
        &mut self,
        sk: StorageKind,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::ATOMIC_MAX_S32, sk, Some(d), &[e0, e1, value]);
        d
    }

    /// Atomic unsigned maximum.
    pub fn atomic_max_u32(
        &mut self,
        sk: StorageKind,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::ATOMIC_MAX_U32, sk, Some(d), &[e0, e1, value]);
        d
    }

    /// Atomic signed minimum.
    pub fn atomic_min_s32(
        &mut self,
        sk: StorageKind,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::ATOMIC_MIN_S32, sk, Some(d), &[e0, e1, value]);
        d
    }

    /// Atomic unsigned minimum.
    pub fn atomic_min_u32(
        &mut self,
        sk: StorageKind,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::ATOMIC_MIN_U32, sk, Some(d), &[e0, e1, value]);
        d
    }

    /// Atomic bitwise OR.
    pub fn atomic_or(
        &mut self,
        sk: StorageKind,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::ATOMIC_OR, sk, Some(d), &[e0, e1, value]);
        d
    }

    /// Atomic swap (exchange).
    pub fn atomic_swap(
        &mut self,
        sk: StorageKind,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::ATOMIC_SWAP, sk, Some(d), &[e0, e1, value]);
        d
    }

    /// Atomic bitwise XOR.
    pub fn atomic_xor(
        &mut self,
        sk: StorageKind,
        e0: Operand,
        e1: Operand,
        value: Operand,
    ) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::ATOMIC_XOR, sk, Some(d), &[e0, e1, value]);
        d
    }

    // -- Return preparation (flow control) ----------------------------------

    /// Stores `0.0` to the clip distances that the guest has disabled, as the host clips
    /// against all planes of a shader that writes any.
    fn zero_disabled_clip_distances(&mut self) {
        use crate::constants::{SUPPORT_BUFFER_BINDING, support_buffer_field};
        use crate::enums::ShaderStage;
        use crate::ir::IoVariable;

        let written = self.clip_distances_written;
        if written == 0 {
            return;
        }

        let clip_io = const_val(IoVariable::ClipDistance as i32);
        let enabled = self.load_binding_2(
            StorageKind::ConstantBuffer,
            SUPPORT_BUFFER_BINDING as i32,
            const_val(support_buffer_field::BDA_PAGE_TABLE_ADDR),
            const_val(3),
        );
        for plane in (0..8).filter(|plane| written & (1 << plane) != 0) {
            let value = self.load_io_indexed(StorageKind::Output, &[clip_io, const_val(plane)]);
            let bit = self.bitwise_and(enabled, const_val(1 << plane));
            let is_enabled = self.i_compare_not_equal(bit, const_val(0));
            let value = self.conditional_select(is_enabled, value, const_f(0.0));
            self.store_io_indexed(StorageKind::Output, &[clip_io, const_val(plane), value]);
        }

        // Vertex shaders initialize the others, and so does the one that forwards the
        // vertices of stages that run as compute.
        if self.definitions.stage != ShaderStage::Vertex && !self.vertex_as_compute {
            super::translator::initialize_clip_distances(self, !written);
        }
    }

    /// Emits vertex-pipeline exit fixups: emulated transform feedback stores, disabled clip
    /// distances, disabled-viewport position scaling, and depth-mode Z remapping.
    ///
    /// Mirrors C# `EmitterContext.PrepareForVertexReturn()`.
    fn emit_vertex_return_fixups(&mut self) {
        use crate::constants::{SUPPORT_BUFFER_BINDING, support_buffer_field};
        use crate::enums::ShaderStage;
        use crate::instructions::attribute_map;
        use crate::ir::IoVariable;
        use crate::translation::resource_reservations::TFE_BUFFERS_COUNT;

        let tfe_emulated = !self.gpu_accessor().query_host_supports_transform_feedback()
            && self.gpu_accessor().query_transform_feedback_enabled()
            && self.definitions.stage == ShaderStage::Vertex;

        if tfe_emulated {
            let vertex_count = self.load_binding_1(
                StorageKind::ConstantBuffer,
                SUPPORT_BUFFER_BINDING as i32,
                const_val(support_buffer_field::TFE_VERTEX_COUNT),
            );

            for tfb_index in 0..TFE_BUFFERS_COUNT {
                let locations = self
                    .gpu_accessor()
                    .query_transform_feedback_varying_locations(tfb_index)
                    .to_vec();
                let stride = self
                    .gpu_accessor()
                    .query_transform_feedback_stride(tfb_index);

                let mut base_offset = self.load_binding_2(
                    StorageKind::ConstantBuffer,
                    SUPPORT_BUFFER_BINDING as i32,
                    const_val(support_buffer_field::TFE_OFFSET),
                    const_val(tfb_index),
                );
                let base_vertex =
                    self.load_io(StorageKind::Input, IoVariable::BaseVertex as i32, None);
                let base_instance =
                    self.load_io(StorageKind::Input, IoVariable::BaseInstance as i32, None);
                let vertex_index =
                    self.load_io(StorageKind::Input, IoVariable::VertexIndex as i32, None);
                let instance_index =
                    self.load_io(StorageKind::Input, IoVariable::InstanceIndex as i32, None);

                let output_vertex_offset = self.i_subtract(vertex_index, base_vertex);
                let output_instance_offset = self.i_subtract(instance_index, base_instance);
                let output_base_vertex = self.i_multiply(output_instance_offset, vertex_count);
                let total_vertex = self.i_add(output_base_vertex, output_vertex_offset);
                let vertex_offset = self.i_multiply(total_vertex, const_val(stride / 4));
                base_offset = self.i_add(base_offset, vertex_offset);

                let binding = self
                    .resource_manager()
                    .reservations
                    .as_ref()
                    .map_or(tfb_index, |r| {
                        r.get_tfe_buffer_storage_buffer_binding(tfb_index)
                    });

                for (j, &location) in locations.iter().enumerate() {
                    if location == 0xff {
                        continue;
                    }
                    let offset = self.i_add(base_offset, const_val(j as i32));
                    let value = attribute_map::generate_attribute_load(
                        self,
                        None,
                        i32::from(location) * 4,
                        true,
                        false,
                    );
                    self.store_binding_2(
                        StorageKind::StorageBuffer,
                        binding,
                        const_val(0),
                        offset,
                        value,
                    );
                }
            }
        }

        self.zero_disabled_clip_distances();

        let pos_io = const_val(IoVariable::Position as i32);

        if self.definitions.viewport_transform_disable() {
            let x = self.load_io_indexed(StorageKind::Output, &[pos_io, const_val(0)]);
            let y = self.load_io_indexed(StorageKind::Output, &[pos_io, const_val(1)]);
            let x_scale = self.load_binding_2(
                StorageKind::ConstantBuffer,
                SUPPORT_BUFFER_BINDING as i32,
                const_val(support_buffer_field::VIEWPORT_INVERSE),
                const_val(0),
            );
            let y_scale = self.load_binding_2(
                StorageKind::ConstantBuffer,
                SUPPORT_BUFFER_BINDING as i32,
                const_val(support_buffer_field::VIEWPORT_INVERSE),
                const_val(1),
            );
            let neg_one = const_f(-1.0);
            let new_x = self.fp_fused_multiply_add(x, x_scale, neg_one, Instruction::FP32);
            let new_y = self.fp_fused_multiply_add(y, y_scale, neg_one, Instruction::FP32);
            self.store_io_indexed(StorageKind::Output, &[pos_io, const_val(0), new_x]);
            self.store_io_indexed(StorageKind::Output, &[pos_io, const_val(1), new_y]);
        }

        if self.definitions.depth_mode()
            && !self.gpu_accessor().query_host_supports_depth_clip_control()
        {
            let z = self.load_io_indexed(StorageKind::Output, &[pos_io, const_val(2)]);
            let w = self.load_io_indexed(StorageKind::Output, &[pos_io, const_val(3)]);
            let half_w = self.fp_multiply(w, const_f(0.5), Instruction::FP32);
            let new_z = self.fp_fused_multiply_add(z, const_f(0.5), half_w, Instruction::FP32);
            self.store_io_indexed(StorageKind::Output, &[pos_io, const_val(2), new_z]);
        }
    }

    /// Prepares for vertex return (geometry shader emit-vertex fixups).
    /// Returns the three saved pre-transform position locals for X, Y, Z.
    ///
    /// Mirrors C# `EmitterContext.PrepareForVertexReturn(out oldXLocal, out oldYLocal, out oldZLocal)`.
    #[allow(clippy::type_complexity)]
    pub fn prepare_for_vertex_return(
        &mut self,
    ) -> (Option<Operand>, Option<Operand>, Option<Operand>) {
        use crate::ir::IoVariable;

        let pos_io = const_val(IoVariable::Position as i32);

        let (old_x, old_y) = if self.definitions.viewport_transform_disable() {
            let x_val = self.load_io_indexed(StorageKind::Output, &[pos_io, const_val(0)]);
            let old_x = local();
            self.copy_to(old_x, x_val);
            let y_val = self.load_io_indexed(StorageKind::Output, &[pos_io, const_val(1)]);
            let old_y = local();
            self.copy_to(old_y, y_val);
            (Some(old_x), Some(old_y))
        } else {
            (None, None)
        };

        let old_z = if self.definitions.depth_mode()
            && !self.gpu_accessor().query_host_supports_depth_clip_control()
        {
            let z_val = self.load_io_indexed(StorageKind::Output, &[pos_io, const_val(2)]);
            let old_z = local();
            self.copy_to(old_z, z_val);
            Some(old_z)
        } else {
            None
        };

        self.emit_vertex_return_fixups();

        (old_x, old_y, old_z)
    }

    fn emit_gp_passthrough_primitive(
        &mut self,
        input_start: i32,
        input_end: i32,
        input_step: i32,
        viewport_index: Option<Operand>,
        layer: Option<Operand>,
    ) {
        use crate::ir::IoVariable;

        let pos_io = const_val(IoVariable::Position as i32);
        let ud_io = const_val(IoVariable::UserDefined as i32);

        let mut prim_index = input_start;
        while prim_index < input_end {
            let pv = const_val(prim_index);
            // Re-emit `ViewportIndex` and `Layer` before every `EmitVertex`
            // because SPIR-V §15.1 leaves all geometry output variables
            // undefined after each `OpEmitVertex`.
            if let Some(vp) = viewport_index {
                self.store_io(
                    StorageKind::Output,
                    IoVariable::ViewportIndex as i32,
                    None,
                    vp,
                );
            }
            if let Some(lyr) = layer {
                self.store_io(StorageKind::Output, IoVariable::Layer as i32, None, lyr);
            }
            for comp in 0..4 {
                let c = const_val(comp);
                let val = self.load_io_indexed(StorageKind::Input, &[pos_io, pv, c]);
                self.store_io_indexed(StorageKind::Output, &[pos_io, c, val]);
            }

            let mut passthrough_attrs = self.attribute_usage.passthrough_attributes;
            while passthrough_attrs != 0 {
                let index = passthrough_attrs.trailing_zeros() as i32;
                let idx_op = const_val(index);
                for comp in 0..4 {
                    let c = const_val(comp);
                    let val = self.load_io_indexed(StorageKind::Input, &[ud_io, idx_op, pv, c]);
                    self.store_io_indexed(StorageKind::Output, &[ud_io, idx_op, c, val]);
                }
                passthrough_attrs &= !(1u32 << index);
            }

            self.emit_vertex();
            prim_index += input_step;
        }

        self.end_primitive();
    }

    /// Prepares for returning from the main function: emits vertex exit fixups,
    /// geometry passthrough emulation, fragment depth/alpha-test/color outputs,
    /// and vertex/geometry-as-compute output writebacks.
    ///
    /// Returns `true` if callers should emit a `RETURN` instruction (returns
    /// `false` when alpha test is `Never` and the fragment was already discarded).
    ///
    /// Mirrors C# `EmitterContext.PrepareForReturn()`.
    ///
    /// # Panics
    ///
    /// Panics if `vertex_as_compute` is enabled without resource reservations
    /// configured on the [`ResourceManager`].
    #[allow(clippy::too_many_lines)]
    pub fn prepare_for_return(&mut self) -> bool {
        use crate::constants::{SUPPORT_BUFFER_BINDING, support_buffer_field};
        use crate::enums::{AlphaTestOp, InputTopology, ShaderStage};
        use crate::ir::IoVariable;
        use crate::translation::target::TranslationFlags;

        if self.is_non_main {
            return true;
        }

        let stage = self.definitions.stage;

        if self.definitions.last_in_vertex_pipeline
            && matches!(
                stage,
                ShaderStage::Vertex | ShaderStage::TessellationEvaluation
            )
            && !self.options.flags.contains(TranslationFlags::VERTEX_A)
        {
            self.emit_vertex_return_fixups();
        } else if stage == ShaderStage::Geometry {
            if self.is_emulated_gp_passthrough() {
                let topology = self.definitions.input_topology();
                let (input_start, input_end, input_step) = match topology {
                    InputTopology::LinesAdjacency => (1, 3, 1),
                    InputTopology::TrianglesAdjacency => (0, 6, 2),
                    _ => (0, topology.input_vertex_count_no_adjacency() as i32, 1),
                };

                let saved_layer = self
                    .gp_passthrough_layer_id
                    .map(|id| self.load_binding(StorageKind::LocalMemory, id));

                if let Some(mask_id) = self.gp_passthrough_viewport_mask_id {
                    let loop_mask_id = self.gp_passthrough_loop_mask_id.unwrap_or_else(|| {
                        let new_id = self.alloc_gp_passthrough_slot("gp_passthrough_loop_mask", 3);
                        self.gp_passthrough_loop_mask_id = Some(new_id);
                        new_id
                    });
                    let raw_mask = self.load_binding(StorageKind::LocalMemory, mask_id);
                    let (vp_per_inv, split_invocations) =
                        self.gp_passthrough_vp_mask_plan.unwrap_or((16, false));
                    // Maxwell / Vulkan `gl_ViewportMask[0]` covers viewports `0..16`.
                    // When 16 viewports exceed one invocation's 1024-component output
                    // budget, partition `0..16` across `gl_InvocationID` slices so
                    // each invocation emits at most `max_output_vertices` while still
                    // broadcasting to every set viewport bit.
                    let init_mask = if split_invocations {
                        let inv_id =
                            self.load_binding(StorageKind::Input, IoVariable::InvocationId as i32);
                        let slice_start = self.i_multiply(inv_id, const_val(vp_per_inv));
                        let slice_bits = (1i32 << vp_per_inv) - 1;
                        let slice_mask = self.shift_left(const_val(slice_bits), slice_start);
                        let mask16 = self.bitwise_and(raw_mask, const_val(0xffff));
                        self.bitwise_and(mask16, slice_mask)
                    } else if vp_per_inv < 16 {
                        let cap_mask = (1i32 << vp_per_inv) - 1;
                        self.bitwise_and(raw_mask, const_val(cap_mask))
                    } else {
                        self.bitwise_and(raw_mask, const_val(0xffff))
                    };
                    self.store_binding(StorageKind::LocalMemory, loop_mask_id, init_mask);

                    let lbl_loop = label();
                    let lbl_done = label();
                    self.mark_label(lbl_loop);
                    let cur_mask = self.load_binding(StorageKind::LocalMemory, loop_mask_id);
                    let has_bits = self.i_compare_not_equal(cur_mask, const_val(0));
                    self.branch_if_false(lbl_done, has_bits);

                    let vp = self.find_lsb(cur_mask);
                    let mask_m1 = self.i_subtract(cur_mask, const_val(1));
                    let next_mask = self.bitwise_and(cur_mask, mask_m1);
                    self.store_binding(StorageKind::LocalMemory, loop_mask_id, next_mask);

                    self.emit_gp_passthrough_primitive(
                        input_start,
                        input_end,
                        input_step,
                        Some(vp),
                        saved_layer,
                    );

                    self.branch(lbl_loop);
                    self.mark_label(lbl_done);
                } else {
                    let saved_vp = self
                        .gp_passthrough_viewport_index_id
                        .map(|id| self.load_binding(StorageKind::LocalMemory, id));
                    self.emit_gp_passthrough_primitive(
                        input_start,
                        input_end,
                        input_step,
                        saved_vp,
                        saved_layer,
                    );
                }
            }
        } else if stage == ShaderStage::Fragment {
            self.generate_alpha_to_coverage_dither_discard();

            let supports_bgra = self.gpu_accessor().query_host_supports_bgra_format();
            let omap_targets = self.definitions.omap_targets;

            if self.definitions.omap_sample_mask {
                let mask_reg = super::translator_context::sample_mask_output_register(omap_targets);
                self.store_io_indexed(
                    StorageKind::Output,
                    &[
                        const_val(IoVariable::SampleMask as i32),
                        const_val(0),
                        register(mask_reg, RegisterType::Gpr),
                    ],
                );
            }

            if self.definitions.omap_depth {
                let depth_reg = super::translator_context::depth_output_register(omap_targets);
                let src = register(depth_reg, RegisterType::Gpr);
                self.store_io(
                    StorageKind::Output,
                    IoVariable::FragmentOutputDepth as i32,
                    None,
                    src,
                );
            }

            let alpha_test_op = self.definitions.alpha_test_compare();
            if alpha_test_op != AlphaTestOp::Always {
                if alpha_test_op == AlphaTestOp::Never {
                    self.discard();
                } else if (omap_targets & 8) != 0 {
                    let comparator = match alpha_test_op {
                        AlphaTestOp::Equal => Instruction::COMPARE_EQUAL,
                        AlphaTestOp::Greater => Instruction::COMPARE_GREATER,
                        AlphaTestOp::GreaterOrEqual => Instruction::COMPARE_GREATER_OR_EQUAL,
                        AlphaTestOp::Less => Instruction::COMPARE_LESS,
                        AlphaTestOp::LessOrEqual => Instruction::COMPARE_LESS_OR_EQUAL,
                        AlphaTestOp::NotEqual => Instruction::COMPARE_NOT_EQUAL,
                        AlphaTestOp::Never | AlphaTestOp::Always => unreachable!(),
                    };

                    let alpha = register(3, RegisterType::Gpr);
                    let alpha_ref = const_f(self.definitions.alpha_test_reference());
                    let alpha_pass = local();
                    self.add(
                        Instruction::FP32 | comparator,
                        Some(alpha_pass),
                        &[alpha, alpha_ref],
                    );
                    let alpha_pass_label = label();

                    self.branch_if_true(alpha_pass_label, alpha_pass);
                    self.discard_conditional();
                    self.mark_label(alpha_pass_label);
                }
            }

            if alpha_test_op == AlphaTestOp::Never {
                return false;
            }

            let frag_color_io = const_val(IoVariable::FragmentOutputColor as i32);
            let mut reg_index_base = 0;

            // NVIDIA `SET_BLEND_FLOAT_OPTION` (`ZERO_TIMES_ANYTHING_IS_ZERO`):
            // On Ampere/Switch 2, NVN2 enables 0x670 = 1 at startup so a float
            // blend term with weight 0 evaluates to 0 even when the fragment
            // shader outputs NaN/Inf RGB alongside alpha = 0 (SRC_ALPHA) or
            // alpha = 1 (ONE_MINUS_SRC_ALPHA). Load the per-RT 2-bit guard
            // mask from `support_buffer.bda_page_table_addr.z` once.
            let is_ampere = self
                .options
                .flags
                .contains(crate::translation::target::TranslationFlags::AMPERE);
            let blend_zero_mask = if is_ampere
                && (0..8).any(|rt| {
                    let m = (omap_targets >> (rt * 4)) & 0xf;
                    (m & 0x7) != 0 && (m & 0x8) != 0
                }) {
                Some(self.load_binding_2(
                    StorageKind::ConstantBuffer,
                    SUPPORT_BUFFER_BINDING as i32,
                    const_val(support_buffer_field::BDA_PAGE_TABLE_ADDR),
                    const_val(2),
                ))
            } else {
                None
            };

            for rt_index in 0..8 {
                let rt_mask = (omap_targets >> (rt_index * 4)) & 0xf;
                let zero_weight = blend_zero_mask.and_then(|bz_mask| {
                    if (rt_mask & 0x7) != 0 && (rt_mask & 0x8) != 0 {
                        let alpha_reg = register(reg_index_base + 3, RegisterType::Gpr);
                        let shifted = if rt_index == 0 {
                            bz_mask
                        } else {
                            self.shift_right_u32(bz_mask, const_val(rt_index * 2))
                        };
                        let g0_bit = self.bitwise_and(shifted, const_val(1));
                        let g0_en = self.i_compare_not_equal(g0_bit, const_val(0));
                        let a_is_0 =
                            self.fp_compare_equal(alpha_reg, const_f(0.0), Instruction::FP32);
                        let hit0 = self.bitwise_and(g0_en, a_is_0);

                        let g1_bit = self.bitwise_and(shifted, const_val(2));
                        let g1_en = self.i_compare_not_equal(g1_bit, const_val(0));
                        let a_is_1 =
                            self.fp_compare_equal(alpha_reg, const_f(1.0), Instruction::FP32);
                        let hit1 = self.bitwise_and(g1_en, a_is_1);

                        Some(self.bitwise_or(hit0, hit1))
                    } else {
                        None
                    }
                });

                for component in 0..4 {
                    let component_enabled = (omap_targets & (1 << (rt_index * 4 + component))) != 0;
                    if !component_enabled {
                        continue;
                    }

                    let mut src = register(reg_index_base + component, RegisterType::Gpr);
                    if component < 3 {
                        if let Some(zw) = zero_weight {
                            let exp_mask = const_val(0x7f80_0000u32 as i32);
                            let exp_bits = self.bitwise_and(src, exp_mask);
                            let is_non_finite = self.i_compare_equal(exp_bits, exp_mask);
                            let sanitize = self.bitwise_and(zw, is_non_finite);
                            src = self.conditional_select(sanitize, const_f(0.0), src);
                        }
                    }

                    // Perform B <-> R swap if needed for BGRA formats (when host lacks BGRA).
                    if !supports_bgra && (component == 0 || component == 2) {
                        let is_bgra = self.load_binding_2(
                            StorageKind::ConstantBuffer,
                            SUPPORT_BUFFER_BINDING as i32,
                            const_val(support_buffer_field::FRAGMENT_IS_BGRA),
                            const_val(rt_index),
                        );

                        let lbl_is_bgra = label();
                        let lbl_end = label();

                        self.branch_if_true(lbl_is_bgra, is_bgra);
                        self.store_io_indexed(
                            StorageKind::Output,
                            &[
                                frag_color_io,
                                const_val(rt_index),
                                const_val(component),
                                src,
                            ],
                        );
                        self.branch(lbl_end);

                        self.mark_label(lbl_is_bgra);
                        self.store_io_indexed(
                            StorageKind::Output,
                            &[
                                frag_color_io,
                                const_val(rt_index),
                                const_val(2 - component),
                                src,
                            ],
                        );
                        self.mark_label(lbl_end);
                    } else {
                        self.store_io_indexed(
                            StorageKind::Output,
                            &[
                                frag_color_io,
                                const_val(rt_index),
                                const_val(component),
                                src,
                            ],
                        );
                    }
                }

                let target_enabled = (omap_targets & (0xf << (rt_index * 4))) != 0;
                if target_enabled {
                    reg_index_base += 4;
                }
            }
        }

        if self.vertex_as_compute {
            if stage == ShaderStage::Vertex {
                let (vertex_info_cb, vertex_output_sb, stride, local_vdata_id) = {
                    let rm = self.resource_manager();
                    let res = rm
                        .reservations
                        .as_ref()
                        .expect("reservations required for vertex-as-compute");
                    (
                        res.vertex_info_constant_buffer_binding,
                        res.vertex_output_storage_buffer_binding,
                        res.output_size_per_invocation,
                        rm.local_vertex_data_memory_id,
                    )
                };

                let vertex_count = self.load_binding_2(
                    StorageKind::ConstantBuffer,
                    vertex_info_cb,
                    const_val(0),
                    const_val(0),
                );
                let gid_io = const_val(IoVariable::GlobalId as i32);
                let output_vertex_offset =
                    self.load_io_indexed(StorageKind::Input, &[gid_io, const_val(0)]);
                let output_instance_offset =
                    self.load_io_indexed(StorageKind::Input, &[gid_io, const_val(1)]);
                let output_base_vertex = self.i_multiply(output_instance_offset, vertex_count);
                let vertex_idx = self.i_add(output_base_vertex, output_vertex_offset);
                let base_offset = self.i_multiply(vertex_idx, const_val(stride));

                for offset in 0..stride {
                    let vertex_offset = self.i_add(base_offset, const_val(offset));
                    let value = self.load_binding_1(
                        StorageKind::LocalMemory,
                        local_vdata_id,
                        const_val(offset),
                    );
                    self.store_binding_2(
                        StorageKind::StorageBuffer,
                        vertex_output_sb,
                        const_val(0),
                        vertex_offset,
                        value,
                    );
                }
            } else if stage == ShaderStage::Geometry {
                let (vertex_info_cb, geo_idx_sb, local_geo_idx_id) = {
                    let rm = self.resource_manager();
                    let res = rm
                        .reservations
                        .as_ref()
                        .expect("reservations required for geometry-as-compute");
                    (
                        res.vertex_info_constant_buffer_binding,
                        res.geometry_index_output_storage_buffer_binding,
                        rm.local_geometry_output_index_count_memory_id,
                    )
                };

                let lbl_loop_head = label();
                let lbl_exit = label();

                self.mark_label(lbl_loop_head);

                let written_indices = self.load_binding(StorageKind::LocalMemory, local_geo_idx_id);
                let max_indices_per_inv = self
                    .definitions
                    .get_geometry_output_index_buffer_stride_per_instance();
                let max_indices_per_prim =
                    max_indices_per_inv * self.definitions.threads_per_input_primitive;

                let done = self.i_compare_greater_or_equal_unsigned(
                    written_indices,
                    const_val(max_indices_per_inv),
                );
                self.branch_if_true(lbl_exit, done);

                let gid_io = const_val(IoVariable::GlobalId as i32);
                let primitive_index =
                    self.load_io_indexed(StorageKind::Input, &[gid_io, const_val(0)]);
                let instance_index =
                    self.load_io_indexed(StorageKind::Input, &[gid_io, const_val(1)]);
                let invocation_id =
                    self.load_io_indexed(StorageKind::Input, &[gid_io, const_val(2)]);
                let primitives_count = self.load_binding_2(
                    StorageKind::ConstantBuffer,
                    vertex_info_cb,
                    const_val(1),
                    const_val(0),
                );
                let inst_prims = self.i_multiply(instance_index, primitives_count);
                let primitive_id = self.i_add(inst_prims, primitive_index);
                let mut ib_offset = self.i_multiply(primitive_id, const_val(max_indices_per_prim));
                let inv_off = self.i_multiply(invocation_id, const_val(max_indices_per_inv));
                ib_offset = self.i_add(ib_offset, inv_off);
                ib_offset = self.i_add(ib_offset, written_indices);

                self.store_binding_2(
                    StorageKind::StorageBuffer,
                    geo_idx_sb,
                    const_val(0),
                    ib_offset,
                    const_val(-1),
                );
                let next_written = self.i_add(written_indices, const_val(1));
                self.store_binding(StorageKind::LocalMemory, local_geo_idx_id, next_written);
                self.branch(lbl_loop_head);

                self.mark_label(lbl_exit);
            }
        }

        true
    }

    /// Emits 2x2 Bayer alpha-to-coverage dither discard when enabled.
    ///
    /// Mirrors C# `EmitterContext.GenerateAlphaToCoverageDitherDiscard()`.
    fn generate_alpha_to_coverage_dither_discard(&mut self) {
        use crate::ir::IoVariable;

        if !self.definitions.alpha_to_coverage_dither_enable()
            || (self.definitions.omap_targets & 8) == 0
        {
            return;
        }

        // 11 11 11 10 10 10 10 00
        // 11 01 01 01 01 00 00 00
        let dither_mask = const_val(0xfbb9_9110_u32 as i32);

        let frag_coord_io = const_val(IoVariable::FragmentCoord as i32);
        let frag_coord_x = self.load_io_indexed(StorageKind::Input, &[frag_coord_io, const_val(0)]);
        let frag_coord_y = self.load_io_indexed(StorageKind::Input, &[frag_coord_io, const_val(1)]);

        let pixel_col = self.fp32_convert_to_u32(frag_coord_x);
        let pixel_row = self.fp32_convert_to_u32(frag_coord_y);
        let x = self.bitwise_and(pixel_col, const_val(1));
        let y = self.bitwise_and(pixel_row, const_val(1));
        let y_shifted = self.shift_left(y, const_val(1));
        let xy = self.bitwise_or(x, y_shifted);

        let alpha = register(3, RegisterType::Gpr);
        let sat_alpha = self.fp_saturate(alpha, Instruction::FP32);
        let scaled_alpha = self.fp_multiply(sat_alpha, const_f(8.0), Instruction::FP32);
        let alpha_u = self.fp32_convert_to_u32(scaled_alpha);
        let quantized_alpha = self.i_minimum_u32(alpha_u, const_val(7));
        let q_shifted = self.shift_left(quantized_alpha, const_val(2));
        let shift = self.bitwise_or(q_shifted, xy);
        let shifted_mask = self.shift_right_u32(dither_mask, shift);
        let opaque = self.bitwise_and(shifted_mask, const_val(1));

        let end_label = label();
        self.branch_if_true(end_label, opaque);
        self.discard_conditional();
        self.mark_label(end_label);
    }

    // -- Load with variable arity -------------------------------------------

    /// Load with one source operand.
    pub fn load_1(&mut self, sk: StorageKind, e0: Operand) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::LOAD, sk, Some(d), &[e0]);
        d
    }

    /// Store with two source operands (id + offset + value).
    pub fn store_2(&mut self, sk: StorageKind, e0: Operand, value: Operand) {
        self.add_with_storage(Instruction::STORE, sk, None, &[e0, value]);
    }

    // -- IO variable load/store (attribute emitter) -------------------------

    /// Load IO variable with no extra indices.
    /// `prim_vertex` may be `None`.
    pub fn load_io(
        &mut self,
        sk: StorageKind,
        io_var: i32,
        prim_vertex: Option<Operand>,
    ) -> Operand {
        let d = local();
        let mut srcs: Vec<Operand> = vec![const_val(io_var)];
        if let Some(pv) = prim_vertex {
            srcs.push(pv);
        }
        self.add_with_storage(Instruction::LOAD, sk, Some(d), &srcs);
        d
    }

    /// Load IO variable with one index; `prim_vertex` inserted before or
    /// after `idx0` depending on caller's logic.
    pub fn load_io_indexed(&mut self, sk: StorageKind, srcs: &[Operand]) -> Operand {
        let d = local();
        self.add_with_storage(Instruction::LOAD, sk, Some(d), srcs);
        d
    }

    /// Store IO variable with no extra indices.
    pub fn store_io(
        &mut self,
        sk: StorageKind,
        io_var: i32,
        prim_vertex: Option<Operand>,
        value: Operand,
    ) {
        let mut srcs: Vec<Operand> = vec![const_val(io_var)];
        if let Some(pv) = prim_vertex {
            srcs.push(pv);
        }
        srcs.push(value);
        self.add_with_storage(Instruction::STORE, sk, None, &srcs);
    }

    /// Store IO variable with indices; caller builds the full source array.
    pub fn store_io_indexed(&mut self, sk: StorageKind, srcs: &[Operand]) {
        self.add_with_storage(Instruction::STORE, sk, None, srcs);
    }

    // -- Texture / Image operations -----------------------------------------

    /// Emits a texture sample operation (mirrors the C#
    /// `EmitterContextInsts.TextureSample`).
    pub fn texture_sample(
        &mut self,
        sampler_type: SamplerType,
        flags: TextureFlags,
        set_and_binding: SetBindingPair,
        component_mask: i32,
        dests: &[Operand],
        sources: &[Operand],
    ) {
        let op = TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            sampler_type,
            TextureFormat::Unknown,
            flags,
            set_and_binding.set_index,
            set_and_binding.binding,
            component_mask,
            dests.to_owned(),
            sources.to_vec(),
        );
        self.operations.push(IrNode::TextureOp(Box::new(op)));
    }

    /// Emits a texture query size operation (single component; mirrors the C#
    /// `EmitterContextInsts.TextureQuerySize`).
    pub fn texture_query_size(
        &mut self,
        sampler_type: SamplerType,
        flags: TextureFlags,
        set_and_binding: SetBindingPair,
        comp_index: i32,
        sources: &[Operand],
    ) -> Operand {
        let dest = local();
        let op = TextureOperation::new(
            Instruction::TEXTURE_QUERY_SIZE,
            sampler_type,
            TextureFormat::Unknown,
            flags,
            set_and_binding.set_index,
            set_and_binding.binding,
            comp_index,
            vec![dest],
            sources.to_vec(),
        );
        self.operations.push(IrNode::TextureOp(Box::new(op)));
        dest
    }

    /// Emits a texture query samples operation (mirrors the C#
    /// `EmitterContextInsts.TextureQuerySamples`).
    pub fn texture_query_samples(
        &mut self,
        sampler_type: SamplerType,
        flags: TextureFlags,
        set_and_binding: SetBindingPair,
        sources: &[Operand],
    ) -> Operand {
        let dest = local();
        let op = TextureOperation::new(
            Instruction::TEXTURE_QUERY_SAMPLES,
            sampler_type,
            TextureFormat::Unknown,
            flags,
            set_and_binding.set_index,
            set_and_binding.binding,
            0,
            vec![dest],
            sources.to_vec(),
        );
        self.operations.push(IrNode::TextureOp(Box::new(op)));
        dest
    }

    /// Emits a LOD query operation (single component; mirrors the C#
    /// `EmitterContextInsts.Lod`).
    pub fn lod_op(
        &mut self,
        sampler_type: SamplerType,
        flags: TextureFlags,
        set_and_binding: SetBindingPair,
        comp_index: i32,
        sources: &[Operand],
    ) -> Operand {
        let dest = local();
        let op = TextureOperation::new(
            Instruction::LOD,
            sampler_type,
            TextureFormat::Unknown,
            flags,
            set_and_binding.set_index,
            set_and_binding.binding,
            comp_index,
            vec![dest],
            sources.to_vec(),
        );
        self.operations.push(IrNode::TextureOp(Box::new(op)));
        dest
    }

    /// Emits an image atomic operation (mirrors the C#
    /// `EmitterContextInsts.ImageAtomic`).
    pub fn image_atomic(
        &mut self,
        sampler_type: SamplerType,
        format: TextureFormat,
        flags: TextureFlags,
        set_and_binding: SetBindingPair,
        sources: &[Operand],
    ) -> Operand {
        let dest = local();
        let op = TextureOperation::new(
            Instruction::IMAGE_ATOMIC,
            sampler_type,
            format,
            flags,
            set_and_binding.set_index,
            set_and_binding.binding,
            0,
            vec![dest],
            sources.to_vec(),
        );
        self.operations.push(IrNode::TextureOp(Box::new(op)));
        dest
    }

    /// Emits an image load operation (mirrors the C#
    /// `EmitterContextInsts.ImageLoad`).
    #[allow(clippy::too_many_arguments)]
    pub fn image_load(
        &mut self,
        sampler_type: SamplerType,
        format: TextureFormat,
        flags: TextureFlags,
        set_and_binding: SetBindingPair,
        component_mask: i32,
        dests: &[Operand],
        sources: &[Operand],
    ) {
        let op = TextureOperation::new(
            Instruction::IMAGE_LOAD,
            sampler_type,
            format,
            flags,
            set_and_binding.set_index,
            set_and_binding.binding,
            component_mask,
            dests.to_owned(),
            sources.to_vec(),
        );
        self.operations.push(IrNode::TextureOp(Box::new(op)));
    }

    /// Emits an image store operation (mirrors the C#
    /// `EmitterContextInsts.ImageStore`).
    pub fn image_store(
        &mut self,
        sampler_type: SamplerType,
        format: TextureFormat,
        flags: TextureFlags,
        set_and_binding: SetBindingPair,
        sources: &[Operand],
    ) {
        let op = TextureOperation::new(
            Instruction::IMAGE_STORE,
            sampler_type,
            format,
            flags,
            set_and_binding.set_index,
            set_and_binding.binding,
            0,
            Vec::new(),
            sources.to_vec(),
        );
        self.operations.push(IrNode::TextureOp(Box::new(op)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoders::inst_name::InstName;
    use crate::decoders::inst_props::InstProps;
    use crate::instructions::{ampere, inst_emit_attribute, inst_emit_flow_control};

    struct DemoteAccessor;

    impl GpuAccessor for DemoteAccessor {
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
            SetBindingPair::new(0, 0)
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            0
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            0
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            0
        }

        fn query_host_supports_demote_to_helper_invocation(&self) -> bool {
            true
        }
    }

    #[test]
    fn shadow_registers_are_above_those_of_all_operations() {
        fn check(context: &mut EmitterContext) {
            let highest = context
                .operations
                .iter()
                .filter_map(IrNode::as_operation)
                .flat_map(|op| op.dests.iter().chain(&op.sources))
                .filter(|operand| operand.op_type == OperandType::Register)
                .map(|operand| operand.register())
                .filter(|reg| reg.reg_type == RegisterType::Shadow)
                .map(|reg| reg.index)
                .max();
            let expected = register(highest.map_or(0, |index| index + 1), RegisterType::Shadow);
            // Without new operations, the result stays the same and nothing is looked at.
            assert_eq!(context.next_shadow_register(), expected);
            assert_eq!(context.emitted_facts.scanned, context.operations_count());
            assert_eq!(context.next_shadow_register(), expected);
        }

        let shadow = |index| register(index, RegisterType::Shadow);
        let gpr = |index| register(index, RegisterType::Gpr);
        let mut context = EmitterContext::new();
        check(&mut context);
        for index in 0..100 {
            context.copy_to(gpr(index % 7), const_val(index));
            check(&mut context);
            let cursor = context.next_shadow_register();
            context.copy_to(cursor, gpr(index % 7));
            check(&mut context);
        }

        // Only used as a source.
        context.copy_to(gpr(0), shadow(150));
        check(&mut context);
        context.copy_to(gpr(0), const_val(0));

        // Operations before the last one that was looked at.
        let count = context.operations_count();
        context.insert_operation(
            count / 2,
            Operation::with_dest(Instruction::COPY, Some(shadow(200)), vec![const_val(0)]),
        );
        assert_eq!(context.emitted_facts.scanned, count / 2);
        check(&mut context);
        let op = context.operations_slice_mut(10..11)[0].as_operation_mut();
        op.expect("operation").dests[0] = shadow(300);
        assert_eq!(context.emitted_facts.scanned, 10);
        check(&mut context);
    }

    /// The `DISCARD` and `DEMOTE` operations that `emit` adds for `op`.
    fn discards(
        op: InstOp,
        language: TargetLanguage,
        emit: fn(&mut EmitterContext),
    ) -> Vec<Instruction> {
        let mut context = EmitterContext::new();
        context.set_gpu_accessor(Arc::new(DemoteAccessor));
        context.options.target_language = language;
        context.curr_op = op;
        emit(&mut context);
        context
            .get_operations()
            .iter()
            .filter_map(|node| node.as_operation().map(|op| op.inst))
            .filter(|&inst| inst == Instruction::DISCARD || inst == Instruction::DEMOTE)
            .collect()
    }

    #[test]
    fn only_conditional_kills_demote() {
        const PT: u64 = 7;
        let ampere_kill =
            |guard: u64, source: u64| ampere::get_op(0, 0x95b | (guard << 12), source << 23);
        let maxwell_kil = |guard: u64, inverted: bool| {
            let raw = (0xe330_u64 << 48) | (u64::from(inverted) << 19) | (guard << 16) | 0xf;
            InstOp::new(0, raw, InstName::Kil, InstProps::NONE)
        };
        let demote = vec![Instruction::DEMOTE];
        let discard = vec![Instruction::DISCARD];

        let spirv = TargetLanguage::Spirv;
        assert_eq!(
            discards(ampere_kill(PT, PT), spirv, ampere::a_kill),
            discard
        );
        assert_eq!(discards(ampere_kill(0, PT), spirv, ampere::a_kill), demote);
        assert_eq!(discards(ampere_kill(PT, 2), spirv, ampere::a_kill), demote);

        let kil = inst_emit_flow_control::kil;
        assert_eq!(discards(maxwell_kil(PT, false), spirv, kil), discard);
        assert_eq!(discards(maxwell_kil(0, false), spirv, kil), demote);
        assert_eq!(discards(maxwell_kil(0, true), spirv, kil), demote);

        // GLSL has no instruction to demote with.
        let glsl = TargetLanguage::Glsl;
        assert_eq!(discards(ampere_kill(0, PT), glsl, ampere::a_kill), discard);
        assert_eq!(discards(maxwell_kil(0, false), glsl, kil), discard);
    }

    struct NoPassthroughAccessor;

    impl GpuAccessor for NoPassthroughAccessor {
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
            SetBindingPair::new(0, 0)
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            0
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            0
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            0
        }

        fn query_host_supports_geometry_shader_passthrough(&self) -> bool {
            false
        }

        fn query_host_supports_viewport_mask(&self) -> bool {
            false
        }
    }

    /// What [`fix_up_clip_distances`] has for the planes that the shader does not write.
    const UNDEFINED: u32 = 7;

    /// Returns the bits of the clip distances of a shader after the fixups, if it writes -1.0
    /// to some.
    fn fix_up_clip_distances(mut ctx: EmitterContext, enabled: u32) -> [u32; 8] {
        use crate::constants::support_buffer_field::BDA_PAGE_TABLE_ADDR;
        use crate::ir::IoVariable;
        use crate::ir::interpreter::evaluate;

        let written = ctx.clip_distances_written;
        if ctx.definitions.stage == crate::enums::ShaderStage::Geometry {
            inst_emit_attribute::emit_out(&mut ctx, true, false);
        } else {
            assert!(ctx.prepare_for_return());
        }

        let clip_io = IoVariable::ClipDistance as u32;
        let mut planes = std::array::from_fn(|i| {
            if written & (1 << i) != 0 {
                (-1.0f32).to_bits()
            } else {
                UNDEFINED
            }
        });
        let mut locals = HashMap::new();
        for node in ctx.get_operations() {
            let op = node.as_operation().unwrap();
            let src: Vec<u32> = op
                .sources
                .iter()
                .map(|operand| match operand.op_type {
                    OperandType::Constant => operand.value as u32,
                    _ => locals[operand],
                })
                .collect();
            let value = match (op.inst, op.storage_kind) {
                (Instruction::EMIT_VERTEX, _) => break,
                (Instruction::LOAD, StorageKind::ConstantBuffer) => {
                    assert_eq!(src, [0, BDA_PAGE_TABLE_ADDR as u32, 3]);
                    enabled
                }
                (Instruction::LOAD, StorageKind::Output) => {
                    assert_eq!(src[0], clip_io);
                    planes[src[1] as usize]
                }
                (Instruction::STORE, StorageKind::Output) => {
                    assert_eq!(src[0], clip_io);
                    planes[src[1] as usize] = src[2];
                    continue;
                }
                (inst, _) => evaluate(inst, &src),
            };
            locals.insert(*op.dest().unwrap(), value);
        }
        planes
    }

    #[test]
    fn disabled_clip_distances_are_zeroed() {
        use crate::enums::ShaderStage::{self, Geometry, TessellationEvaluation, Vertex};

        let context = |stage: ShaderStage, is_last, written| {
            let mut ctx = make_emulated_gp_passthrough_context();
            ctx.definitions.stage = stage;
            ctx.definitions.gp_passthrough = false;
            ctx.definitions.last_in_vertex_pipeline = is_last;
            ctx.clip_distances_written = written;
            ctx
        };
        let written = 0b1000_0111;
        // This has planes that the shader does not write, and bits that are no planes.
        let enabled = 0b1111_0000_1010;
        for stage in [Vertex, TessellationEvaluation, Geometry] {
            let x = (-1.0f32).to_bits();
            let o = if stage == Vertex { UNDEFINED } else { 0 };
            let planes = fix_up_clip_distances(context(stage, true, written), enabled);
            assert_eq!(planes, [0, x, 0, o, o, o, o, 0]);

            // The next stage gets what was written. Without any planes, nothing is clipped.
            let o = UNDEFINED;
            let planes = fix_up_clip_distances(context(stage, false, written), 0);
            assert_eq!(planes, [x, x, x, o, o, o, o, x]);
            assert_eq!(fix_up_clip_distances(context(stage, true, 0), 0), [o; 8]);
        }

        // The output of compute shaders only has room for the written ones.
        let mut ctx = context(Geometry, true, written);
        ctx.vertex_as_compute = true;
        let [x, o] = [(-1.0f32).to_bits(), UNDEFINED];
        let planes = fix_up_clip_distances(ctx, enabled);
        assert_eq!(planes, [0, x, 0, o, o, o, o, 0]);
    }

    fn make_emulated_gp_passthrough_context() -> EmitterContext {
        use crate::enums::{InputTopology, OutputTopology, ShaderStage};
        use crate::program::GpuGraphicsState;

        let accessor: Arc<dyn GpuAccessor> = Arc::new(NoPassthroughAccessor);
        let gs = GpuGraphicsState {
            topology: InputTopology::Triangles,
            ..GpuGraphicsState::default()
        };
        let mut ctx = EmitterContext::new();
        ctx.definitions = ShaderDefinitions::graphics(
            ShaderStage::Geometry,
            gs,
            true,
            1,
            OutputTopology::TriangleStrip,
            3,
        );
        ctx.set_gpu_accessor(Arc::clone(&accessor));
        ctx.set_resource_manager(ResourceManager::new(ShaderStage::Geometry, accessor, None));
        ctx
    }

    /// Interprets emitted IR for a `gp_passthrough` shader and returns the list
    /// of emitted primitives, each as a vector of `(viewport_index, layer)` pairs
    /// observed at each `EMIT_VERTEX`.
    fn run_gp_passthrough_ir_invocation(
        ops: &[IrNode],
        invocation_id: i32,
    ) -> Vec<Vec<(Option<i32>, Option<i32>)>> {
        use crate::ir::IoVariable;

        let mut label_pos: HashMap<i32, usize> = HashMap::new();
        for (i, node) in ops.iter().enumerate() {
            let Some(op) = node.as_operation() else {
                continue;
            };
            if op.inst == Instruction::MARK_LABEL {
                label_pos.insert(op.dest().expect("label dest").value, i);
            }
        }

        let mut locals: HashMap<i32, i32> = HashMap::new();
        let mut local_mem: HashMap<i32, i32> = HashMap::new();
        let mut cur_vp: Option<i32> = None;
        let mut cur_layer: Option<i32> = None;
        let mut cur_prim: Vec<(Option<i32>, Option<i32>)> = Vec::new();
        let mut prims: Vec<Vec<(Option<i32>, Option<i32>)>> = Vec::new();

        let eval = |op: Operand, locals: &HashMap<i32, i32>| -> i32 {
            match op.op_type {
                OperandType::Constant => op.value,
                OperandType::LocalVariable => *locals.get(&op.value).expect("defined local"),
                other => panic!("unexpected operand type {other:?}"),
            }
        };

        let mut pc = 0usize;
        let mut steps = 0usize;
        while pc < ops.len() {
            steps += 1;
            assert!(steps < 10_000, "infinite loop in gp_passthrough IR");
            let Some(op) = ops[pc].as_operation() else {
                pc += 1;
                continue;
            };
            match op.inst {
                Instruction::MARK_LABEL => {}
                Instruction::BRANCH => {
                    pc = label_pos[&op.dest().expect("branch label").value];
                    continue;
                }
                Instruction::BRANCH_IF_FALSE => {
                    if eval(op.sources[0], &locals) == 0 {
                        pc = label_pos[&op.dest().expect("branch label").value];
                        continue;
                    }
                }
                Instruction::LOAD if op.storage_kind == StorageKind::LocalMemory => {
                    let id = eval(op.sources[0], &locals);
                    locals.insert(
                        op.dest().expect("load dest").value,
                        *local_mem.get(&id).expect("initialized local_mem"),
                    );
                }
                Instruction::LOAD if op.storage_kind == StorageKind::Input => {
                    let io_var = eval(op.sources[0], &locals);
                    let val = if io_var == IoVariable::InvocationId as i32 {
                        invocation_id
                    } else {
                        0
                    };
                    locals.insert(op.dest().expect("load dest").value, val);
                }
                Instruction::STORE if op.storage_kind == StorageKind::LocalMemory => {
                    let id = eval(op.sources[0], &locals);
                    let val = eval(op.sources[1], &locals);
                    local_mem.insert(id, val);
                }
                Instruction::STORE if op.storage_kind == StorageKind::Output => {
                    let io_var = eval(op.sources[0], &locals);
                    let val = eval(*op.sources.last().expect("store value"), &locals);
                    if io_var == IoVariable::ViewportIndex as i32 {
                        cur_vp = Some(val);
                    } else if io_var == IoVariable::Layer as i32 {
                        cur_layer = Some(val);
                    }
                }
                Instruction::BITWISE_AND => {
                    let v = eval(op.sources[0], &locals) & eval(op.sources[1], &locals);
                    locals.insert(op.dest().expect("dest").value, v);
                }
                Instruction::MULTIPLY => {
                    let v = eval(op.sources[0], &locals).wrapping_mul(eval(op.sources[1], &locals));
                    locals.insert(op.dest().expect("dest").value, v);
                }
                Instruction::SHIFT_LEFT => {
                    let v = eval(op.sources[0], &locals)
                        .wrapping_shl(eval(op.sources[1], &locals) as u32);
                    locals.insert(op.dest().expect("dest").value, v);
                }
                Instruction::SUBTRACT => {
                    let v = eval(op.sources[0], &locals).wrapping_sub(eval(op.sources[1], &locals));
                    locals.insert(op.dest().expect("dest").value, v);
                }
                Instruction::COMPARE_NOT_EQUAL => {
                    let v = if eval(op.sources[0], &locals) == eval(op.sources[1], &locals) {
                        IR_FALSE
                    } else {
                        IR_TRUE
                    };
                    locals.insert(op.dest().expect("dest").value, v);
                }
                Instruction::FIND_LSB => {
                    let raw = eval(op.sources[0], &locals) as u32;
                    let lsb = if raw == 0 {
                        -1
                    } else {
                        raw.trailing_zeros() as i32
                    };
                    locals.insert(op.dest().expect("dest").value, lsb);
                }
                Instruction::EMIT_VERTEX => {
                    cur_prim.push((cur_vp, cur_layer));
                    // SPIR-V §15.1: outputs become undefined after `OpEmitVertex`.
                    cur_vp = None;
                    cur_layer = None;
                }
                Instruction::END_PRIMITIVE => {
                    prims.push(std::mem::take(&mut cur_prim));
                }
                other => panic!("unexpected instruction {other:?}"),
            }
            pc += 1;
        }
        prims
    }

    fn run_gp_passthrough_ir(ops: &[IrNode]) -> Vec<Vec<(Option<i32>, Option<i32>)>> {
        run_gp_passthrough_ir_invocation(ops, 0)
    }

    #[test]
    fn gp_passthrough_viewport_mask_culls_zero_and_broadcasts_multibit() {
        use crate::instructions::attribute_map;
        use crate::ir::IoVariable;

        // 1. `mask == 0` -> 0 emitted primitives (true culling).
        let mut ctx_cull = make_emulated_gp_passthrough_context();
        attribute_map::generate_attribute_store(&mut ctx_cull, 0x3a0, false, const_val(0));
        assert!(ctx_cull.prepare_for_return());
        assert!(
            ctx_cull.definitions.max_output_vertices >= 48,
            "multi-viewport emulation must expand max_output_vertices (got {})",
            ctx_cull.definitions.max_output_vertices
        );
        assert!(
            ctx_cull
                .resource_manager()
                .gp_passthrough_emulated_viewport_mask
        );
        let ops_cull = ctx_cull.get_operations();
        // Must never emit `IoVariable::ViewportMask` output directly.
        let emits_viewport_mask_io = ops_cull.iter().any(|n| {
            n.as_operation().is_some_and(|op| {
                op.inst == Instruction::STORE
                    && op.storage_kind == StorageKind::Output
                    && op.sources.first().copied()
                        == Some(const_val(IoVariable::ViewportMask as i32))
            })
        });
        assert!(!emits_viewport_mask_io);
        assert!(
            run_gp_passthrough_ir(&ops_cull).is_empty(),
            "ViewportMask == 0 must cull the primitive completely"
        );

        // 2. Multi-bit `mask == 0b10110` (viewports 1, 2, 4) with `Layer = 3`.
        let mut ctx_bcast = make_emulated_gp_passthrough_context();
        attribute_map::generate_attribute_store(&mut ctx_bcast, 0x064, false, const_val(3));
        attribute_map::generate_attribute_store(&mut ctx_bcast, 0x3a0, false, const_val(0b10110));
        assert!(ctx_bcast.prepare_for_return());
        let prims = run_gp_passthrough_ir(&ctx_bcast.get_operations());
        assert_eq!(
            prims,
            vec![
                vec![(Some(1), Some(3)), (Some(1), Some(3)), (Some(1), Some(3))],
                vec![(Some(2), Some(3)), (Some(2), Some(3)), (Some(2), Some(3))],
                vec![(Some(4), Some(3)), (Some(4), Some(3)), (Some(4), Some(3))],
            ]
        );
    }

    #[test]
    fn gp_passthrough_reemits_viewport_index_and_layer_before_every_vertex() {
        use crate::instructions::attribute_map;

        let mut ctx = make_emulated_gp_passthrough_context();
        attribute_map::generate_attribute_store(&mut ctx, 0x068, false, const_val(5));
        attribute_map::generate_attribute_store(&mut ctx, 0x064, false, const_val(2));
        assert!(ctx.prepare_for_return());
        // Single-primitive passthrough without `ViewportMask` keeps `max_output_vertices == 3`.
        assert_eq!(ctx.definitions.max_output_vertices, 3);
        let prims = run_gp_passthrough_ir(&ctx.get_operations());
        assert_eq!(
            prims,
            vec![vec![
                (Some(5), Some(2)),
                (Some(5), Some(2)),
                (Some(5), Some(2)),
            ]]
        );
    }

    #[test]
    fn gp_passthrough_viewport_mask_splits_invocations_when_output_budget_caps_vertices() {
        use crate::instructions::attribute_map;

        // Triangle topology + 4 user vec4 outputs -> 15 + 16 = 31 comps/vert ->
        // floor(1024 / 31) = 33 verts -> 11 viewports/invocation -> 2 invocations
        // so all 16 viewports emit while each invocation stays <= 33 OutputVertices.
        let mut ctx = make_emulated_gp_passthrough_context();
        ctx.attribute_usage.used_output_attributes = 0b1111;
        attribute_map::generate_attribute_store(&mut ctx, 0x3a0, false, const_val(0xffff));
        assert!(ctx.prepare_for_return());
        let max_output_vertices = ctx.definitions.max_output_vertices;
        assert_eq!(max_output_vertices, 33);
        assert_eq!(ctx.definitions.threads_per_input_primitive, 2);

        let ops = ctx.get_operations();
        let inv0 = run_gp_passthrough_ir_invocation(&ops, 0);
        let inv1 = run_gp_passthrough_ir_invocation(&ops, 1);

        assert_eq!(inv0.len(), 11);
        assert_eq!(inv1.len(), 5);
        assert!(
            (inv0.len() * 3) as i32 <= max_output_vertices
                && (inv1.len() * 3) as i32 <= max_output_vertices,
            "no invocation may exceed declared OutputVertices"
        );

        let emitted_vps: Vec<i32> = inv0
            .iter()
            .chain(inv1.iter())
            .map(|tri| tri[0].0.expect("viewport index"))
            .collect();
        assert_eq!(emitted_vps, (0..16).collect::<Vec<i32>>());
    }
}
