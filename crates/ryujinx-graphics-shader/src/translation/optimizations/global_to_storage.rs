// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Global-to-storage pass.
//!
//! Rewrites global memory operations to use storage buffer accesses.
//! When a global address can be traced back to a known constant-buffer
//! base/size pair, the pass either inlines a storage-buffer operation or
//! generates a helper function call.

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;

use crate::gpu_accessor::GpuAccessor;
use crate::ir::{
    BasicBlock, Instruction, IrFunction, IrNode, Operand, OperandType, Operation, PhiNode,
    StorageKind, TextureFlags,
};
use crate::translation::control_flow_graph::ControlFlowGraph;
use crate::translation::emitter_context::{self, EmitterContext};
use crate::translation::helper_function_manager::HelperFunctionManager;
use crate::translation::optimizations::def_index::{
    DefLookup, LocalMap, LocalPairSet, LocalSet, phi_def, primary_def,
};
use crate::translation::optimizations::utils;
use crate::translation::resource_manager::ResourceManager;
use crate::translation::target::TargetLanguage;

const DRIVER_RESERVED_CB: i32 = 0;

// ---------------------------------------------------------------------------
// GtsContext -- caches generated helper functions and shared-memory targets
// ---------------------------------------------------------------------------

struct Entry {
    function_id: usize,
    inst: Instruction,
    storage_kind: StorageKind,
    is_multi_target: bool,
    has_bda_fallback: bool,
    target_cbs: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum LsMemoryType {
    Local,
    Shared,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct LsKey {
    base_offset: Operand,
    const_offset: i32,
    mem_type: LsMemoryType,
}

/// Instruction, storage kind, and whether the memory is read-only.
type BdaKey = (Instruction, StorageKind, bool);

/// Words of a naturally aligned 64-bit or 128-bit access that one `BdaGlobal*` call
/// can take care of, provided that they are not found in a storage buffer.
struct WideAccess {
    inst: Instruction,
    /// Number of words covered by the call.
    words: usize,
    /// Position of each word in its block, and its number within the call. Both are
    /// in ascending order. Unused words of a load are missing.
    members: Vec<(usize, usize)>,
    /// The function to call, once the first word turned out to need one.
    function_id: Option<usize>,
}

struct GtsContext {
    entries: Vec<Entry>,
    shared_entries: HashMap<LsKey, HashMap<u32, SearchResult>>,
    bda_entries: HashMap<BdaKey, usize>,
    wide_accesses: Vec<WideAccess>,
    /// Index into [`Self::wide_accesses`] by `(block_index, op_index)` of its members.
    wide_members: HashMap<(usize, usize), usize>,
}

impl GtsContext {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            shared_entries: HashMap::new(),
            bda_entries: HashMap::new(),
            wide_accesses: Vec::new(),
            wide_members: HashMap::new(),
        }
    }

    fn add_function(
        &mut self,
        hfm: &mut HelperFunctionManager,
        base_op: &Operation,
        is_multi_target: bool,
        has_bda_fallback: bool,
        target_cbs: &[u32],
        function: IrFunction,
    ) -> usize {
        let function_id = hfm.add_function(function);
        self.entries.push(Entry {
            function_id,
            inst: base_op.inst,
            storage_kind: base_op.storage_kind,
            is_multi_target,
            has_bda_fallback,
            target_cbs: target_cbs.to_vec(),
        });
        function_id
    }

    fn try_get_function_id(
        &self,
        base_op: &Operation,
        is_multi_target: bool,
        has_bda_fallback: bool,
        target_cbs: &[u32],
    ) -> Option<usize> {
        for entry in &self.entries {
            if entry.inst != base_op.inst
                || entry.storage_kind != base_op.storage_kind
                || entry.is_multi_target != is_multi_target
                || entry.has_bda_fallback != has_bda_fallback
                || entry.target_cbs.len() != target_cbs.len()
            {
                continue;
            }
            if entry.target_cbs == target_cbs {
                return Some(entry.function_id);
            }
        }
        None
    }

    fn add_memory_target_cb(
        &mut self,
        mem_type: LsMemoryType,
        base_offset: Operand,
        const_offset: i32,
        target_cb: u32,
        result: SearchResult,
    ) {
        let key = LsKey {
            base_offset,
            const_offset,
            mem_type,
        };
        let target_cbs = self.shared_entries.entry(key).or_default();
        if let Some(existing) = target_cbs.get_mut(&target_cb) {
            if existing.offset.is_some()
                && (existing.offset != result.offset
                    || existing.const_offset != result.const_offset)
            {
                *existing = SearchResult::new(result.sb_cb_slot, result.sb_cb_offset);
            }
        } else {
            target_cbs.insert(target_cb, result);
        }
    }

    fn try_get_memory_target_cb(
        &self,
        mem_type: LsMemoryType,
        base_offset: Operand,
        const_offset: i32,
    ) -> Option<SearchResult> {
        let key = LsKey {
            base_offset,
            const_offset,
            mem_type,
        };
        if let Some(target_cbs) = self.shared_entries.get(&key) {
            if target_cbs.len() == 1 {
                let result = *target_cbs.values().next().unwrap();
                if result.found() {
                    return Some(result);
                }
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// SearchResult
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct SearchResult {
    sb_cb_slot: i32,
    sb_cb_offset: i32,
    offset: Option<Operand>,
    const_offset: i32,
}

impl SearchResult {
    const NOT_FOUND: Self = Self {
        sb_cb_slot: -1,
        sb_cb_offset: 0,
        offset: None,
        const_offset: 0,
    };

    const fn new(sb_cb_slot: i32, sb_cb_offset: i32) -> Self {
        Self {
            sb_cb_slot,
            sb_cb_offset,
            offset: None,
            const_offset: 0,
        }
    }

    const fn with_offset(
        sb_cb_slot: i32,
        sb_cb_offset: i32,
        offset: Operand,
        const_offset: i32,
    ) -> Self {
        Self {
            sb_cb_slot,
            sb_cb_offset,
            offset: Some(offset),
            const_offset,
        }
    }

    const fn found(&self) -> bool {
        self.sb_cb_slot != -1
    }
}

// ---------------------------------------------------------------------------
// run_pass -- main entry point
// ---------------------------------------------------------------------------

/// Runs the global-to-storage lowering over `blocks`.
///
/// # Panics
///
/// Panics on internal invariant violations.
pub fn run_pass(
    hfm: &mut HelperFunctionManager,
    blocks: &mut [BasicBlock],
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    target_language: TargetLanguage,
    is_ampere: bool,
) {
    let mut gts_ctx = GtsContext::new();
    let mut def_map = DefMap::build(blocks);

    if target_language == TargetLanguage::Spirv
        && gpu_accessor.query_host_supports_buffer_device_address()
    {
        collect_wide_accesses(&mut gts_ctx, Defs::new(blocks, &def_map));
    }
    clear_wide_kinds(blocks);

    for blk_index in 0..blocks.len() {
        for op_index in 0..blocks[blk_index].operations.len() {
            let Some(op) = blocks[blk_index].operations[op_index].as_operation() else {
                continue;
            };

            if is_global_memory(op.storage_kind) {
                if try_finish_wide_access(&gts_ctx, &mut def_map, blocks, blk_index, op_index) {
                    continue;
                }

                let op = Defs::new(blocks, &def_map).operation_at(blk_index, op_index);
                let inst = op.inst;
                let has_dest = op.dest().is_some();
                let replaced = replace_global_with_storage(
                    &mut gts_ctx,
                    &mut def_map,
                    hfm,
                    resource_manager,
                    gpu_accessor,
                    target_language,
                    is_ampere,
                    blocks,
                    blk_index,
                    op_index,
                );

                if !replaced {
                    gpu_accessor.log(&format!(
                        "Failed to reserve storage buffer for global memory operation \"{inst:?}\"."
                    ));
                    if has_dest {
                        blocks[blk_index].operations[op_index]
                            .as_operation_mut()
                            .unwrap()
                            .turn_into_copy(Operand::constant(0));
                    } else {
                        def_map.remove(blk_index, op_index);
                    }
                }
            } else if op.inst == Instruction::STORE
                && (op.storage_kind == StorageKind::SharedMemory
                    || op.storage_kind == StorageKind::LocalMemory)
            {
                let defs = Defs::new(blocks, &def_map);
                if let Some((mem_type, base_offset, const_off)) = try_get_memory_offsets(defs, op) {
                    let value = *op.source(op.sources_count() - 1);
                    let result =
                        find_unique_base_address_cb(&gts_ctx, defs, blk_index, value, false);
                    if result.found() {
                        let target_cb =
                            pack_cb_slot_and_offset(result.sb_cb_slot, result.sb_cb_offset);
                        gts_ctx.add_memory_target_cb(
                            mem_type,
                            base_offset,
                            const_off,
                            target_cb,
                            result,
                        );
                    }
                }
            }
        }
    }

    def_map.apply_edits(blocks);
}

// ---------------------------------------------------------------------------
// is_global_memory / is_small_int
// ---------------------------------------------------------------------------

const fn is_global_memory(sk: StorageKind) -> bool {
    matches!(
        sk,
        StorageKind::GlobalMemory
            | StorageKind::GlobalMemoryS8
            | StorageKind::GlobalMemoryS16
            | StorageKind::GlobalMemoryU8
            | StorageKind::GlobalMemoryU16
    ) || is_wide_global_memory(sk)
}

/// Returns `true` for the words of naturally aligned 64-bit and 128-bit accesses.
const fn is_wide_global_memory(sk: StorageKind) -> bool {
    matches!(
        sk,
        StorageKind::GlobalMemory64 | StorageKind::GlobalMemory128
    )
}

/// Returns `true` if there are any writes to global memory in `blocks`, including
/// atomic operations.
pub(crate) fn has_global_memory_writes(blocks: &[BasicBlock]) -> bool {
    blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(IrNode::as_operation)
        .any(|op| {
            is_global_memory(op.storage_kind)
                && (op.inst == Instruction::STORE || op.inst.is_atomic())
        })
}

const fn is_small_int(sk: StorageKind) -> bool {
    matches!(
        sk,
        StorageKind::GlobalMemoryS8
            | StorageKind::GlobalMemoryS16
            | StorageKind::GlobalMemoryU8
            | StorageKind::GlobalMemoryU16
    )
}

// ---------------------------------------------------------------------------
// replace_global_with_storage
// ---------------------------------------------------------------------------

/// Replaces the global memory operation at `op_index`. Returns `false`, leaving
/// the operation as it was, if that is not possible.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn replace_global_with_storage(
    gts_ctx: &mut GtsContext,
    def_map: &mut DefMap,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    target_language: TargetLanguage,
    is_ampere: bool,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    op_index: usize,
) -> bool {
    let defs = Defs::new(blocks, def_map);
    let op = defs.operation_at(blk_index, op_index);
    let global_address = *op.source(0);
    let global_address_high = (op.sources_count() > 1).then(|| *op.source(1));

    let mut result = find_unique_base_address_cb(gts_ctx, defs, blk_index, global_address, true);
    if let Some(hi) = global_address_high.filter(|_| is_ampere) {
        // On Ampere, implicit-GEMM / DLSS conv kernels initialize a pointer from
        // a 64-bit CB base (`c0[0x58] + tile_off`) and then step it inside a loop
        // by adding 64-bit CB stride deltas (`ptr = phi + c0[0x84]`, `c0[0x86]`,
        // ..., `c0[0x92]`). Shallow `ADD` matching falsely latches onto the delta
        // word (`va = 0x80` -> unmapped -> zeros) or onto a 32-bit scalar uniform
        // offset (`cb1[0]` = 0x8/0x10/0x130) added to a dynamic 64-bit pointer.
        // Trace to the root 64-bit CB base and reject any low-only CB match whose
        // upper half `(slot, off + 1)` is absent from `global_address_high`.
        match find_root_base_address_cb_ampere(gts_ctx, defs, blk_index, global_address, hi) {
            RootCb::Found(slot, off) => {
                if !result.found() || result.sb_cb_slot != slot || result.sb_cb_offset != off {
                    result = SearchResult::new(slot, off);
                }
            }
            RootCb::Ambiguous => {
                // Multiple distinct 64-bit CB bases reach this address: do not
                // collapse onto a single target; fall through to multi-target/BDA.
                result = SearchResult::NOT_FOUND;
            }
            RootCb::None | RootCb::Cycle => {
                if result.found()
                    && !ampere_hi_contains_cb_pair(
                        defs,
                        blk_index,
                        hi,
                        result.sb_cb_slot,
                        result.sb_cb_offset,
                    )
                {
                    result = SearchResult::NOT_FOUND;
                }
                if !result.found() {
                    result = find_unique_base_address_cb_deep(
                        gts_ctx,
                        defs,
                        blk_index,
                        global_address,
                        global_address_high,
                    );
                }
            }
        }
    } else if !result.found() {
        result = find_unique_base_address_cb_deep(
            gts_ctx,
            defs,
            blk_index,
            global_address,
            global_address_high,
        );
    }

    if result.found() {
        let offset = compute_offset(
            def_map,
            blk_index,
            op_index,
            global_address,
            gpu_accessor,
            &result,
        );

        let op = Defs::new(blocks, def_map).operation_at(blk_index, op_index);
        if can_use_inline_storage_op(op, target_language) {
            if generate_inline_storage_op(
                resource_manager,
                def_map,
                blocks,
                blk_index,
                op_index,
                offset,
                &result,
            ) {
                return true;
            }
        } else if let Some(function_id) = try_generate_single_target_storage_op(
            gts_ctx,
            hfm,
            resource_manager,
            target_language,
            op,
            &result,
        ) {
            generate_call_storage_op(
                def_map,
                blocks,
                blk_index,
                op_index,
                Some(offset),
                function_id,
            );
            return true;
        }
        // On Ampere (`GA10B`) with Vulkan BDA, shaders can access more than
        // 16 distinct storage buffers via CB-stored GPU VAs. When the fixed
        // 16-SSBO slot table fills up, fall back to a `PhysicalStorageBuffer64`
        // page-table walk on the original 64-bit GPU VA rather than dropping
        // the load/store to zero.
        if is_ampere
            && target_language == TargetLanguage::Spirv
            && gpu_accessor.query_host_supports_buffer_device_address()
        {
            return try_generate_bda_call(
                gts_ctx,
                def_map,
                hfm,
                resource_manager,
                blocks,
                blk_index,
                op_index,
            );
        }
        false
    } else {
        let defs = Defs::new(blocks, def_map);
        let Some(target) = try_generate_multi_target_storage_op(
            gts_ctx,
            defs,
            hfm,
            resource_manager,
            gpu_accessor,
            target_language,
            is_ampere,
            blk_index,
            defs.operation_at(blk_index, op_index),
        ) else {
            return false;
        };
        match target {
            CallTarget::Function(function_id) => {
                generate_call_storage_op(def_map, blocks, blk_index, op_index, None, function_id);
                true
            }
            CallTarget::Bda => try_generate_bda_call(
                gts_ctx,
                def_map,
                hfm,
                resource_manager,
                blocks,
                blk_index,
                op_index,
            ),
        }
    }
}

/// Computes the storage buffer offset from the global address.
///
/// Queues the operations computing the offset for insertion before `op_index`.
fn compute_offset(
    def_map: &mut DefMap,
    blk_index: usize,
    op_index: usize,
    global_address: Operand,
    gpu_accessor: &dyn GpuAccessor,
    result: &SearchResult,
) -> Operand {
    let storage_unaligned = gpu_accessor.query_has_unaligned_storage_buffer();

    if storage_unaligned {
        let base_address = emitter_context::cbuf(result.sb_cb_slot, result.sb_cb_offset);
        let alignment = gpu_accessor.query_host_storage_buffer_offset_alignment();
        let base_address_masked = emitter_context::local();
        let host_offset = emitter_context::local();

        def_map.insert_before(
            blk_index,
            op_index,
            Operation::new(
                Instruction::BITWISE_AND,
                0,
                vec![base_address_masked],
                vec![base_address, Operand::constant(-alignment)],
            ),
        );
        def_map.insert_before(
            blk_index,
            op_index,
            Operation::new(
                Instruction::SUBTRACT,
                0,
                vec![host_offset],
                vec![global_address, base_address_masked],
            ),
        );
        host_offset
    } else if let Some(base_offset) = result.offset {
        if result.const_offset != 0 {
            let new_offset = emitter_context::local();
            def_map.insert_before(
                blk_index,
                op_index,
                Operation::new(
                    Instruction::ADD,
                    0,
                    vec![new_offset],
                    vec![base_offset, Operand::constant(result.const_offset)],
                ),
            );
            new_offset
        } else {
            base_offset
        }
    } else {
        let base_address = emitter_context::cbuf(result.sb_cb_slot, result.sb_cb_offset);
        let host_offset = emitter_context::local();
        def_map.insert_before(
            blk_index,
            op_index,
            Operation::new(
                Instruction::SUBTRACT,
                0,
                vec![host_offset],
                vec![global_address, base_address],
            ),
        );
        host_offset
    }
}

fn can_use_inline_storage_op(op: &Operation, target_language: TargetLanguage) -> bool {
    if op.storage_kind != StorageKind::GlobalMemory {
        return false;
    }
    (op.inst != Instruction::ATOMIC_MAX_S32 && op.inst != Instruction::ATOMIC_MIN_S32)
        || target_language == TargetLanguage::Spirv
}

// ---------------------------------------------------------------------------
// generate_inline_storage_op
// ---------------------------------------------------------------------------

/// Returns `false` if there is no storage buffer binding left.
fn generate_inline_storage_op(
    resource_manager: &mut ResourceManager,
    def_map: &mut DefMap,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    op_index: usize,
    offset: Operand,
    result: &SearchResult,
) -> bool {
    let op = Defs::new(blocks, def_map).operation_at(blk_index, op_index);
    let is_store = op.inst == Instruction::STORE || op.inst.is_atomic();

    let Some(binding) = resource_manager.try_get_storage_buffer_binding(
        result.sb_cb_slot,
        result.sb_cb_offset,
        is_store,
    ) else {
        return false;
    };

    let word_offset = emitter_context::local();
    let inst = op.inst;
    let dest = op.dest().copied();
    let sources_count = op.sources_count();

    let sources = if inst == Instruction::ATOMIC_COMPARE_AND_SWAP {
        vec![
            Operand::constant(binding),
            Operand::constant(0),
            word_offset,
            *op.source(sources_count - 2),
            *op.source(sources_count - 1),
        ]
    } else if is_store {
        vec![
            Operand::constant(binding),
            Operand::constant(0),
            word_offset,
            *op.source(sources_count - 1),
        ]
    } else {
        vec![
            Operand::constant(binding),
            Operand::constant(0),
            word_offset,
        ]
    };

    def_map.insert_before(
        blk_index,
        op_index,
        Operation::new(
            Instruction::SHIFT_RIGHT_U32,
            0,
            vec![word_offset],
            vec![offset, Operand::constant(2)],
        ),
    );
    blocks[blk_index].operations[op_index] = IrNode::Op(Operation::with_storage(
        inst,
        StorageKind::StorageBuffer,
        dest,
        sources,
    ));
    true
}

// ---------------------------------------------------------------------------
// generate_call_storage_op
// ---------------------------------------------------------------------------

fn generate_call_storage_op(
    def_map: &mut DefMap,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    op_index: usize,
    offset: Option<Operand>,
    function_id: usize,
) {
    let op = Defs::new(blocks, def_map).operation_at(blk_index, op_index);
    let sources_count = op.sources_count();
    let returns_value = op.dest().is_some();

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let mut sources = Vec::with_capacity(sources_count + 2);
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    sources.push(Operand::constant(function_id as i32));

    if let Some(off) = offset {
        sources.push(off);
        for src_idx in 2..sources_count {
            sources.push(*op.source(src_idx));
        }
    } else {
        for src_idx in 0..sources_count {
            sources.push(*op.source(src_idx));
        }
    }

    if returns_value {
        let ret_val = emitter_context::local();
        def_map.insert_before(
            blk_index,
            op_index,
            Operation::new(Instruction::CALL, 0, vec![ret_val], sources),
        );
        blocks[blk_index].operations[op_index]
            .as_operation_mut()
            .unwrap()
            .turn_into_copy(ret_val);
    } else {
        blocks[blk_index].operations[op_index] =
            IrNode::Op(Operation::new(Instruction::CALL, 0, Vec::new(), sources));
    }
}

// ---------------------------------------------------------------------------
// Global memory accesses through the BDA page table
// ---------------------------------------------------------------------------

/// Replaces the operation at `op_index`, which is on global memory outside of all
/// known storage buffers, with a call of a `BdaGlobal*` function. Returns `false`,
/// leaving the operation as it was, if there is no such function.
fn try_generate_bda_call(
    gts_ctx: &mut GtsContext,
    def_map: &mut DefMap,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    op_index: usize,
) -> bool {
    if let Some(&access_index) = gts_ctx.wide_members.get(&(blk_index, op_index)) {
        let access = &gts_ctx.wide_accesses[access_index];
        // The remaining words follow the first one. If that one is in a storage
        // buffer, there is no single call for all of them.
        if access.members[0].0 == op_index {
            let (inst, words) = (access.inst, access.words);
            let function_id = get_or_create_wide_bda_function(
                gts_ctx,
                hfm,
                resource_manager,
                inst == Instruction::STORE,
                words,
            );
            gts_ctx.wide_accesses[access_index].function_id = Some(function_id);
            return try_finish_wide_access(gts_ctx, def_map, blocks, blk_index, op_index);
        }
    }

    let op = Defs::new(blocks, def_map).operation_at(blk_index, op_index);
    let Some(function_id) = try_generate_bda_global_op(gts_ctx, hfm, resource_manager, op) else {
        return false;
    };
    generate_call_storage_op(def_map, blocks, blk_index, op_index, None, function_id);
    true
}

/// Finds the wide accesses among the words marked as such.
fn collect_wide_accesses(gts_ctx: &mut GtsContext, defs: Defs<'_>) {
    let mut handles = None;
    for (blk_index, block) in defs.blocks.iter().enumerate() {
        // Words of the access being collected, as `(op_index, word)`.
        let mut members: Vec<(usize, usize)> = Vec::new();
        for (op_index, node) in block.operations.iter().enumerate() {
            let word = node
                .as_operation()
                .filter(|op| is_wide_global_memory(op.storage_kind));
            let is_end = word.map_or_else(
                || !can_move_global_access_across(node),
                |op| {
                    members.last().is_some_and(|&(last_index, _)| {
                        !is_same_wide_access(defs, defs.operation_at(blk_index, last_index), op)
                    })
                },
            );
            if is_end {
                add_wide_access(gts_ctx, defs, &mut handles, blk_index, &members);
                members.clear();
            }
            if let Some(op) = word {
                #[allow(clippy::cast_sign_loss)]
                members.push((op_index, op.index as usize));
            }
        }
        add_wide_access(gts_ctx, defs, &mut handles, blk_index, &members);
    }
}

/// Returns `true` if the words `first` and `second` belong to one aligned access, with
/// `second` at the higher address.
fn is_same_wide_access(defs: Defs<'_>, first: &Operation, second: &Operation) -> bool {
    let words = second.index - first.index;
    first.inst == second.inst
        && first.storage_kind == second.storage_kind
        && words > 0
        && first.source(1) == second.source(1)
        && constant_distance(defs, *first.source(0), *second.source(0)) == Some(words * 4)
}

/// Splits an address into a value and the constant that is added to it.
fn split_constant_offset(defs: Defs<'_>, address: Operand) -> (Operand, i32) {
    if address.op_type == OperandType::Constant {
        return (Operand::constant(0), address.value);
    }
    let add = defs
        .defining_op(address)
        .filter(|op| op.inst == Instruction::ADD);
    if let Some(add) = add {
        let (a, b) = (*add.source(0), *add.source(1));
        if b.op_type == OperandType::Constant {
            return (a, b.value);
        }
        if a.op_type == OperandType::Constant {
            return (b, a.value);
        }
    }
    (address, 0)
}

/// Returns the difference of two addresses, if it is known to be a constant.
fn constant_distance(defs: Defs<'_>, from: Operand, to: Operand) -> Option<i32> {
    let (from_base, from_offset) = split_constant_offset(defs, from);
    let (to_base, to_offset) = split_constant_offset(defs, to);
    if from_base == to_base {
        Some(to_offset.wrapping_sub(from_offset))
    } else if to_base == from {
        Some(to_offset)
    } else if from_base == to {
        Some(from_offset.wrapping_neg())
    } else {
        None
    }
}

/// Returns `true` if `node` neither accesses writable memory nor affects anything but
/// the value that it defines.
fn can_move_global_access_across(node: &IrNode) -> bool {
    match node {
        IrNode::Comment(_) => true,
        IrNode::Op(op) => {
            op.inst.opcode() != Instruction::CALL.opcode()
                && matches!(
                    op.storage_kind,
                    StorageKind::None | StorageKind::ConstantBuffer
                )
                && op
                    .dest()
                    .is_some_and(|dest| dest.op_type == OperandType::LocalVariable)
        }
        _ => false,
    }
}

/// Registers the wide access made of `members`, if a single call can perform it.
fn add_wide_access(
    gts_ctx: &mut GtsContext,
    defs: Defs<'_>,
    handles: &mut Option<LocalSet>,
    blk_index: usize,
    members: &[(usize, usize)],
) {
    let (&[(first_index, first_word), _, ..], &[.., (_, last_word)]) = (members, members) else {
        return;
    };
    let first = defs.operation_at(blk_index, first_index);
    let mut words = if first.storage_kind == StorageKind::GlobalMemory64 {
        2
    } else {
        4
    };
    let mut base_word = 0;
    if first.inst == Instruction::STORE {
        // The words in between must not be written.
        if members.len() != words {
            return;
        }
    } else {
        if words == 4 && first_word / 2 == last_word / 2 {
            words = 2;
            base_word = first_word & !1;
        }
        // The bindless passes only look up the first result of an operation, so the
        // words of texture handles are loaded one by one.
        let handles = handles.get_or_insert_with(|| bindless_handle_locals(defs));
        let is_handle = members.iter().any(|&(op_index, word)| {
            let dest = defs.operation_at(blk_index, op_index).dest();
            word != base_word && dest.is_some_and(|dest| handles.contains(&dest.value))
        });
        if is_handle {
            return;
        }
    }

    let access_index = gts_ctx.wide_accesses.len();
    for &(op_index, _) in members {
        gts_ctx
            .wide_members
            .insert((blk_index, op_index), access_index);
    }
    gts_ctx.wide_accesses.push(WideAccess {
        inst: first.inst,
        words,
        members: members
            .iter()
            .map(|&(op_index, word)| (op_index, word - base_word))
            .collect(),
        function_id: None,
    });
}

/// Returns all locals that the handles of bindless textures are computed from.
fn bindless_handle_locals(defs: Defs<'_>) -> LocalSet {
    let mut pending: Vec<Operand> = defs
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(IrNode::as_texture_op)
        .filter(|tex_op| tex_op.flags.contains(TextureFlags::BINDLESS))
        .filter_map(|tex_op| tex_op.op.sources.first().copied())
        .collect();
    let mut handles = LocalSet::default();
    while let Some(operand) = pending.pop() {
        if operand.op_type != OperandType::LocalVariable || !handles.insert(operand.value) {
            continue;
        }
        if let Some(phi) = defs.phi(operand) {
            pending.extend((0..phi.sources_count()).map(|index| *phi.source(index)));
        } else if let Some(op) = defs.defining_op(operand) {
            // The passes do not follow the address of a load.
            if op.storage_kind == StorageKind::None {
                pending.extend_from_slice(&op.sources);
            }
        }
    }
    handles
}

/// Turns the words of wide accesses into plain 32-bit accesses.
fn clear_wide_kinds(blocks: &mut [BasicBlock]) {
    for node in blocks.iter_mut().flat_map(|block| &mut block.operations) {
        if let Some(op) = node.as_operation_mut() {
            if is_wide_global_memory(op.storage_kind) {
                op.storage_kind = StorageKind::GlobalMemory;
                op.index = 0;
            }
        }
    }
}

/// Handles the operation at `op_index` if it belongs to a wide access for which a
/// function was chosen. Otherwise, returns `false`.
///
/// Loads are performed by the first word and stores by the last one, where all values
/// are available. The operations of the other words are removed.
fn try_finish_wide_access(
    gts_ctx: &GtsContext,
    def_map: &mut DefMap,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    op_index: usize,
) -> bool {
    let access = gts_ctx
        .wide_members
        .get(&(blk_index, op_index))
        .map(|&access_index| &gts_ctx.wide_accesses[access_index]);
    let Some((access, function_id)) = access.and_then(|a| Some((a, a.function_id?))) else {
        return false;
    };
    let is_store = access.inst == Instruction::STORE;
    let (first_index, first_word) = access.members[0];
    let (last_index, _) = access.members[access.members.len() - 1];
    if op_index != if is_store { last_index } else { first_index } {
        def_map.remove(blk_index, op_index);
        return true;
    }

    let first = Defs::new(blocks, def_map).operation_at(blk_index, first_index);
    let (first_lo, hi) = (*first.source(0), *first.source(1));
    let lo = address_of_word_0(def_map, blocks, blk_index, op_index, first_lo, first_word);
    let defs = Defs::new(blocks, def_map);
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let mut sources = vec![Operand::constant(function_id as i32), lo, hi];
    let mut dests = Vec::new();
    if is_store {
        sources.extend(
            access
                .members
                .iter()
                .map(|&(member_index, _)| *defs.operation_at(blk_index, member_index).source(2)),
        );
    } else {
        dests.resize(access.words, Operand::undefined());
        for &(member_index, word) in &access.members {
            if let Some(&dest) = defs.operation_at(blk_index, member_index).dest() {
                dests[word] = dest;
            }
        }
        for dest in &dests {
            if dest.op_type == OperandType::LocalVariable {
                def_map.positions.insert(dest.value, (blk_index, op_index));
            }
        }
    }
    blocks[blk_index].operations[op_index] =
        IrNode::Op(Operation::new(Instruction::CALL, 0, dests, sources));
    true
}

/// Returns the low half of the address of an access whose word `word` is at `word_lo`.
/// If there is no such value yet, it is computed before the operation at `op_index`.
///
/// The high half is the same for all words, as the access is aligned.
fn address_of_word_0(
    def_map: &mut DefMap,
    blocks: &[BasicBlock],
    blk_index: usize,
    op_index: usize,
    word_lo: Operand,
    word: usize,
) -> Operand {
    if word == 0 {
        return word_lo;
    }
    let (base, word_offset) = split_constant_offset(Defs::new(blocks, def_map), word_lo);
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let offset = word_offset.wrapping_sub(word as i32 * 4);
    if offset == 0 {
        return base;
    }
    if base.op_type == OperandType::Constant {
        return Operand::constant(base.value.wrapping_add(offset));
    }
    let lo = emitter_context::local();
    def_map.insert_before(
        blk_index,
        op_index,
        Operation::new(
            Instruction::ADD,
            0,
            vec![lo],
            vec![base, Operand::constant(offset)],
        ),
    );
    lo
}

// ---------------------------------------------------------------------------
// Single-target helper function generation
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn try_generate_single_target_storage_op(
    gts_ctx: &mut GtsContext,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    target_language: TargetLanguage,
    operation: &Operation,
    result: &SearchResult,
) -> Option<usize> {
    let target_cbs = vec![pack_cb_slot_and_offset(
        result.sb_cb_slot,
        result.sb_cb_offset,
    )];

    if let Some(fid) = gts_ctx.try_get_function_id(operation, false, false, &target_cbs) {
        return Some(fid);
    }

    let in_arguments_count = if operation.inst == Instruction::ATOMIC_COMPARE_AND_SWAP {
        3
    } else if operation.inst == Instruction::STORE || operation.inst.is_atomic() {
        2
    } else {
        1
    };

    let mut ctx = EmitterContext::new();

    let offset = emitter_context::argument(0);
    let compare = if in_arguments_count == 3 {
        Some(emitter_context::argument(1))
    } else {
        None
    };
    let value = if in_arguments_count >= 2 {
        Some(emitter_context::argument(in_arguments_count - 1))
    } else {
        None
    };

    let result_value = try_generate_storage_op(
        resource_manager,
        target_language,
        &mut ctx,
        operation.inst,
        operation.storage_kind,
        offset,
        compare,
        value,
        result,
    )?;

    let returns_value = result_value.is_some();
    if let Some(rv) = result_value {
        ctx.return_val(rv);
    } else {
        ctx.return_void();
    }

    let function_name = get_function_name(operation, false, &target_cbs);
    let cfg = ControlFlowGraph::create(ctx.get_operations());
    let function = IrFunction::new(
        cfg.blocks,
        function_name,
        returns_value,
        in_arguments_count,
        0,
    );

    let fid = gts_ctx.add_function(hfm, operation, false, false, &target_cbs, function);
    Some(fid)
}

// ---------------------------------------------------------------------------
// Multi-target helper function generation
// ---------------------------------------------------------------------------

/// What to call for a global memory operation without a unique storage buffer.
enum CallTarget {
    /// The generated function with this id.
    Function(usize),
    /// A `BdaGlobal*` function, see [`try_generate_bda_call`].
    Bda,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn try_generate_multi_target_storage_op(
    gts_ctx: &mut GtsContext,
    defs: Defs<'_>,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    target_language: TargetLanguage,
    is_ampere: bool,
    blk_index: usize,
    operation: &Operation,
) -> Option<CallTarget> {
    let can_bda = target_language == TargetLanguage::Spirv
        && gpu_accessor.query_host_supports_buffer_device_address();
    // Phi worklist entries are phi destination ids: SSA gives each phi a
    // unique destination, standing in for the C# `PhiNode` object identity.
    let mut phis: VecDeque<&PhiNode> = VecDeque::new();
    let mut visited = LocalSet::default();
    let mut target_cbs: Vec<u32> = Vec::new();
    let mut has_untraced_phi = false;

    let mut global_address = *operation.source(0);

    // Strip a constant add to find the base address for phi resolution.
    if let Some(add_op) = defs.defining_op(global_address) {
        if add_op.inst == Instruction::ADD {
            let src1 = *add_op.source(0);
            let src2 = *add_op.source(1);
            if src1.op_type == OperandType::Constant && src2.op_type == OperandType::LocalVariable {
                global_address = src2;
            } else if src1.op_type == OperandType::LocalVariable
                && src2.op_type == OperandType::Constant
            {
                global_address = src1;
            }
        }
    }

    if let Some(phi) = defs.phi(global_address) {
        if visited.insert(phi.dest.map_or(i32::MIN, |d| d.value)) {
            phis.push_back(phi);
        }
    } else {
        let result =
            find_unique_base_address_cb(gts_ctx, defs, blk_index, *operation.source(0), false);
        if result.found() {
            let hi_ok = !is_ampere
                || operation.sources_count() <= 1
                || ampere_hi_contains_cb_pair(
                    defs,
                    blk_index,
                    *operation.source(1),
                    result.sb_cb_slot,
                    result.sb_cb_offset,
                );
            if is_ampere && can_bda && (result.sb_cb_slot != DRIVER_RESERVED_CB || !hi_ok) {
                has_untraced_phi = true;
            } else if hi_ok {
                target_cbs.push(pack_cb_slot_and_offset(
                    result.sb_cb_slot,
                    result.sb_cb_offset,
                ));
            }
        }
    }

    // Walk phi chains.
    while let Some(phi) = phis.pop_front() {
        for src_idx in 0..phi.sources_count() {
            let phi_block_idx = phi.block(src_idx);
            let phi_source = *phi.source(src_idx);

            let mut result =
                find_unique_base_address_cb(gts_ctx, defs, phi_block_idx, phi_source, false);
            if !result.found() {
                result = find_unique_base_address_cb_deep(
                    gts_ctx,
                    defs,
                    phi_block_idx,
                    phi_source,
                    None,
                );
            }
            if result.found() {
                if is_ampere && can_bda && result.sb_cb_slot != DRIVER_RESERVED_CB {
                    has_untraced_phi = true;
                } else {
                    let target_cb = pack_cb_slot_and_offset(result.sb_cb_slot, result.sb_cb_offset);
                    if !target_cbs.contains(&target_cb) {
                        target_cbs.push(target_cb);
                    }
                }
            } else if let Some(inner) = defs.phi(phi_source) {
                if visited.insert(inner.dest.map_or(i32::MIN, |d| d.value)) {
                    phis.push_back(inner);
                }
            } else {
                has_untraced_phi = true;
            }
        }
    }

    target_cbs.sort_unstable();

    // Reserve the storage buffers up front, so that the decision about the fallback and
    // the key of the function are both based on the targets that end up in the function.
    let is_write = operation.inst == Instruction::STORE || operation.inst.is_atomic();
    let traced_targets_count = target_cbs.len();
    target_cbs.retain(|&target_cb| {
        let (sb_cb_slot, sb_cb_offset) = unpack_cb_slot_and_offset(target_cb);
        resource_manager
            .try_get_storage_buffer_binding(sb_cb_slot, sb_cb_offset, is_write)
            .is_some()
    });
    let has_unreserved_target = target_cbs.len() != traced_targets_count;
    if has_unreserved_target && target_cbs.is_empty() && !can_bda {
        return None;
    }

    if target_cbs.is_empty() {
        if can_bda && bda_global_name(operation).is_some() {
            return Some(CallTarget::Bda);
        }
        if std::env::var_os("RYUJINX_GTS_TRACE").is_some() {
            static CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 30 {
                fn fmt_tree(defs: Defs<'_>, opnd: Operand, depth: usize) -> String {
                    if depth == 0 {
                        return format!("{:?}({})", opnd.op_type, opnd.value);
                    }
                    match opnd.op_type {
                        OperandType::Constant => format!("const({:#x})", opnd.value),
                        OperandType::ConstantBuffer => {
                            format!("cb[{}][{:#x}]", opnd.cbuf_slot(), opnd.cbuf_offset() * 4)
                        }
                        OperandType::LocalVariable => defs.defining_op(opnd).map_or_else(
                            || {
                                defs.phi(opnd).map_or_else(
                                    || format!("L{}", opnd.value),
                                    |phi| {
                                        let srcs: Vec<String> = (0..phi.sources_count().min(3))
                                            .map(|i| fmt_tree(defs, *phi.source(i), depth - 1))
                                            .collect();
                                        format!("PHI({})", srcs.join(", "))
                                    },
                                )
                            },
                            |op| {
                                let srcs: Vec<String> = (0..op.sources_count())
                                    .map(|i| fmt_tree(defs, *op.source(i), depth - 1))
                                    .collect();
                                format!("{:?}/{:?}({})", op.inst, op.storage_kind, srcs.join(", "))
                            },
                        ),
                        _ => format!("{:?}({})", opnd.op_type, opnd.value),
                    }
                }
                eprintln!(
                    "[gts-miss] inst={:?} sk={:?} lo={} | hi={}",
                    operation.inst,
                    operation.storage_kind,
                    fmt_tree(defs, *operation.source(0), 5),
                    fmt_tree(defs, *operation.source(1), 4),
                );
            }
        }
        gpu_accessor.log(&format!(
            "Failed to find storage buffer for global memory operation \"{:?}\".",
            operation.inst
        ));
    }

    let needs_fallback = has_untraced_phi || has_unreserved_target;
    let bda_fallback_fid = if needs_fallback && can_bda {
        try_generate_bda_global_op(gts_ctx, hfm, resource_manager, operation)
    } else {
        None
    };
    if has_unreserved_target && bda_fallback_fid.is_none() {
        gpu_accessor.log(&format!(
            "Failed to reserve {} of {traced_targets_count} storage buffers for global memory \
             operation \"{:?}\".",
            traced_targets_count - target_cbs.len(),
            operation.inst
        ));
    }
    let has_bda_fallback = bda_fallback_fid.is_some();

    if let Some(fid) = gts_ctx.try_get_function_id(operation, true, has_bda_fallback, &target_cbs) {
        return Some(CallTarget::Function(fid));
    }

    let in_arguments_count = if operation.inst == Instruction::ATOMIC_COMPARE_AND_SWAP {
        4
    } else if operation.inst == Instruction::STORE || operation.inst.is_atomic() {
        3
    } else {
        2
    };

    let mut ctx = EmitterContext::new();

    let global_address_low = emitter_context::argument(0);
    let global_address_high = emitter_context::argument(1);

    for &target_cb in &target_cbs {
        let (sb_cb_slot, sb_cb_offset) = unpack_cb_slot_and_offset(target_cb);

        let base_addr_low = emitter_context::cbuf(sb_cb_slot, sb_cb_offset);
        let base_addr_high = emitter_context::cbuf(sb_cb_slot, sb_cb_offset + 1);
        let size = emitter_context::cbuf(sb_cb_slot, sb_cb_offset + 2);

        let offset = ctx.i_subtract(global_address_low, base_addr_low);
        let borrow = ctx.i_compare_less_unsigned(global_address_low, base_addr_low);
        let in_range_low = ctx.i_compare_less_unsigned(offset, size);
        let addr_high_borrowed = ctx.i_add(global_address_high, borrow);
        let in_range_high = ctx.i_compare_equal(addr_high_borrowed, base_addr_high);
        let in_range = ctx.bitwise_and(in_range_low, in_range_high);

        let lbl_skip = emitter_context::label();
        ctx.branch_if_false(lbl_skip, in_range);

        let compare = if in_arguments_count == 4 {
            Some(emitter_context::argument(2))
        } else {
            None
        };
        let value = if in_arguments_count >= 3 {
            Some(emitter_context::argument(in_arguments_count - 1))
        } else {
            None
        };

        let alignment = gpu_accessor.query_host_storage_buffer_offset_alignment();
        let base_address_masked =
            ctx.bitwise_and(base_addr_low, emitter_context::const_val(-alignment));
        let host_offset = ctx.i_subtract(global_address_low, base_address_masked);

        let search_result = SearchResult::new(sb_cb_slot, sb_cb_offset);

        let result_value = try_generate_storage_op(
            resource_manager,
            target_language,
            &mut ctx,
            operation.inst,
            operation.storage_kind,
            host_offset,
            compare,
            value,
            &search_result,
        );

        // All targets have a binding at this point, so that this only fails for
        // operations that are not supported on any storage buffer.
        if let Some(rv) = result_value? {
            ctx.return_val(rv);
        } else {
            ctx.return_void();
        }

        ctx.mark_label(lbl_skip);
    }

    let returns_value = operation.dest().is_some();
    if let Some(bda_fid) = bda_fallback_fid {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let mut call_srcs = Vec::with_capacity(1 + in_arguments_count as usize);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        call_srcs.push(Operand::constant(bda_fid as i32));
        for a in 0..in_arguments_count {
            call_srcs.push(emitter_context::argument(a));
        }
        if returns_value {
            let rv = emitter_context::local();
            ctx.add_operation(Operation::new(Instruction::CALL, 0, vec![rv], call_srcs));
            ctx.return_val(rv);
        } else {
            ctx.add_operation(Operation::new(Instruction::CALL, 0, Vec::new(), call_srcs));
            ctx.return_void();
        }
    } else if returns_value {
        ctx.return_val(emitter_context::const_val(0));
    } else {
        ctx.return_void();
    }

    let mut function_name = get_function_name(operation, true, &target_cbs);
    if has_bda_fallback {
        function_name.push_str("_BdaFallback");
    }
    let cfg = ControlFlowGraph::create(ctx.get_operations());
    let function = IrFunction::new(
        cfg.blocks,
        function_name,
        returns_value,
        in_arguments_count,
        0,
    );

    let fid = gts_ctx.add_function(
        hfm,
        operation,
        true,
        has_bda_fallback,
        &target_cbs,
        function,
    );
    Some(CallTarget::Function(fid))
}

/// Returns `true` for loads from memory that is known to be read-only.
fn is_const_load(operation: &Operation) -> bool {
    operation.inst == Instruction::LOAD
        && operation.storage_kind == StorageKind::GlobalMemory
        && operation.index == 1
}

/// Returns the name of the `BdaGlobal*` function for a single operation, if any.
fn bda_global_name(operation: &Operation) -> Option<&'static str> {
    let name = match operation.inst {
        Instruction::LOAD => match operation.storage_kind {
            StorageKind::GlobalMemory if is_const_load(operation) => "BdaGlobalConstLoad32",
            StorageKind::GlobalMemory => "BdaGlobalLoad32",
            StorageKind::GlobalMemoryU8 => "BdaGlobalLoadU8",
            StorageKind::GlobalMemoryS8 => "BdaGlobalLoadS8",
            StorageKind::GlobalMemoryU16 => "BdaGlobalLoadU16",
            StorageKind::GlobalMemoryS16 => "BdaGlobalLoadS16",
            _ => return None,
        },
        Instruction::STORE => match operation.storage_kind {
            StorageKind::GlobalMemory => "BdaGlobalStore32",
            StorageKind::GlobalMemoryU8 | StorageKind::GlobalMemoryS8 => "BdaGlobalStore8",
            StorageKind::GlobalMemoryU16 | StorageKind::GlobalMemoryS16 => "BdaGlobalStore16",
            _ => return None,
        },
        Instruction::ATOMIC_ADD if !is_small_int(operation.storage_kind) => "BdaGlobalAtomicAdd",
        Instruction::ATOMIC_AND if !is_small_int(operation.storage_kind) => "BdaGlobalAtomicAnd",
        Instruction::ATOMIC_OR if !is_small_int(operation.storage_kind) => "BdaGlobalAtomicOr",
        Instruction::ATOMIC_XOR if !is_small_int(operation.storage_kind) => "BdaGlobalAtomicXor",
        Instruction::ATOMIC_MIN_U32 if !is_small_int(operation.storage_kind) => {
            "BdaGlobalAtomicMinU32"
        }
        Instruction::ATOMIC_MAX_U32 if !is_small_int(operation.storage_kind) => {
            "BdaGlobalAtomicMaxU32"
        }
        Instruction::ATOMIC_MIN_S32 if !is_small_int(operation.storage_kind) => {
            "BdaGlobalAtomicMinS32"
        }
        Instruction::ATOMIC_MAX_S32 if !is_small_int(operation.storage_kind) => {
            "BdaGlobalAtomicMaxS32"
        }
        Instruction::ATOMIC_SWAP if !is_small_int(operation.storage_kind) => "BdaGlobalAtomicSwap",
        Instruction::ATOMIC_COMPARE_AND_SWAP if !is_small_int(operation.storage_kind) => {
            "BdaGlobalAtomicCas"
        }
        _ => return None,
    };
    Some(name)
}

/// Registers (or reuses) the `BdaGlobal*` function for a single operation.
fn try_generate_bda_global_op(
    gts_ctx: &mut GtsContext,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    operation: &Operation,
) -> Option<usize> {
    let name = bda_global_name(operation)?;
    let in_arguments_count = if operation.inst == Instruction::ATOMIC_COMPARE_AND_SWAP {
        4
    } else if operation.inst == Instruction::STORE || operation.inst.is_atomic() {
        3
    } else {
        2
    };
    Some(get_or_create_bda_function(
        gts_ctx,
        hfm,
        resource_manager,
        (
            operation.inst,
            operation.storage_kind,
            is_const_load(operation),
        ),
        name,
        in_arguments_count,
        u8::from(operation.dest().is_some()),
    ))
}

/// Registers (or reuses) the `BdaGlobal*` function that loads or stores `words` words
/// at an aligned address. Loads return a vector, stores take one argument per word.
fn get_or_create_wide_bda_function(
    gts_ctx: &mut GtsContext,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    is_store: bool,
    words: usize,
) -> usize {
    let (inst, storage_kind, name, in_arguments_count, return_components) = match (is_store, words)
    {
        (false, 2) => (
            Instruction::LOAD,
            StorageKind::GlobalMemory64,
            "BdaGlobalLoad64",
            2,
            2,
        ),
        (false, _) => (
            Instruction::LOAD,
            StorageKind::GlobalMemory128,
            "BdaGlobalLoad128",
            2,
            4,
        ),
        (true, 2) => (
            Instruction::STORE,
            StorageKind::GlobalMemory64,
            "BdaGlobalStore64",
            4,
            0,
        ),
        (true, _) => (
            Instruction::STORE,
            StorageKind::GlobalMemory128,
            "BdaGlobalStore128",
            6,
            0,
        ),
    };
    get_or_create_bda_function(
        gts_ctx,
        hfm,
        resource_manager,
        (inst, storage_kind, false),
        name,
        in_arguments_count,
        return_components,
    )
}

/// Registers (or reuses) a named `BdaGlobal*` helper function that the SPIR-V
/// backend lowers directly to a 2-level `PhysicalStorageBuffer64` page-table
/// lookup + load/store/atomic using `support_buffer.bda_page_table_addr`.
fn get_or_create_bda_function(
    gts_ctx: &mut GtsContext,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    key: BdaKey,
    name: &str,
    in_arguments_count: i32,
    return_components: u8,
) -> usize {
    resource_manager.uses_global_bda = true;
    if key.0 == Instruction::STORE || key.0.is_atomic() {
        resource_manager.uses_global_bda_write = true;
    }
    if let Some(&fid) = gts_ctx.bda_entries.get(&key) {
        return fid;
    }

    let mut ctx = EmitterContext::new();
    // Touch all input arguments in a benign stub so structured-IR type inference
    // assigns concrete 32-bit integer types to every parameter; SPIR-V codegen
    // replaces the entire body of `BdaGlobal*` functions with native BDA IR.
    let mut acc = emitter_context::argument(0);
    for a in 1..in_arguments_count {
        acc = ctx.bitwise_or(acc, emitter_context::argument(a));
    }
    if return_components > 0 {
        let results = vec![acc; usize::from(return_components)];
        ctx.add_operation(Operation::new(Instruction::RETURN, 0, Vec::new(), results));
    } else {
        ctx.return_void();
    }

    let cfg = ControlFlowGraph::create(ctx.get_operations());
    let function = IrFunction::with_return_components(
        cfg.blocks,
        name.to_owned(),
        return_components,
        in_arguments_count,
        0,
    );
    let fid = hfm.add_function(function);
    gts_ctx.bda_entries.insert(key, fid);
    fid
}

// ---------------------------------------------------------------------------
// try_generate_storage_op -- generate the body of a storage buffer operation
// ---------------------------------------------------------------------------

/// Generates storage-buffer read/write/atomic code using `ctx`.
/// Returns `Some(Some(result_operand))` for loads/atomics,
/// `Some(None)` for stores, or `None` on failure.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::option_option
)]
fn try_generate_storage_op(
    resource_manager: &mut ResourceManager,
    target_language: TargetLanguage,
    ctx: &mut EmitterContext,
    inst: Instruction,
    storage_kind: StorageKind,
    offset: Operand,
    compare: Option<Operand>,
    value: Option<Operand>,
    result: &SearchResult,
) -> Option<Option<Operand>> {
    let is_store = inst.is_atomic() || inst == Instruction::STORE;

    let binding = resource_manager.try_get_storage_buffer_binding(
        result.sb_cb_slot,
        result.sb_cb_offset,
        is_store,
    )?;

    let word_offset = ctx.shift_right_u32(offset, emitter_context::const_val(2));

    if inst.is_atomic() {
        // Small-int atomics not implemented (same as C#).
        if is_small_int(storage_kind) {
            return None;
        }

        let val = value.unwrap();
        let result_value = generate_atomic_storage_op(
            ctx,
            target_language,
            inst,
            binding,
            word_offset,
            compare,
            val,
        );

        result_value.map(Some)
    } else if inst == Instruction::STORE {
        let val = value.unwrap();
        let bit_size = match storage_kind {
            StorageKind::GlobalMemoryS8 | StorageKind::GlobalMemoryU8 => 8,
            StorageKind::GlobalMemoryS16 | StorageKind::GlobalMemoryU16 => 16,
            _ => 32,
        };

        if bit_size < 32 {
            let bit_offset = get_bit_offset(ctx, offset);
            generate_atomic_cas_loop(ctx, word_offset, binding, |c, mem_value| {
                c.bitfield_insert(
                    mem_value,
                    val,
                    bit_offset,
                    emitter_context::const_val(bit_size),
                )
            });
        } else {
            ctx.store_binding_2(
                StorageKind::StorageBuffer,
                binding,
                emitter_context::const_val(0),
                word_offset,
                val,
            );
        }

        Some(None)
    } else {
        let mut loaded = ctx.load_binding_2(
            StorageKind::StorageBuffer,
            binding,
            emitter_context::const_val(0),
            word_offset,
        );

        if is_small_int(storage_kind) {
            let bit_offset = get_bit_offset(ctx, offset);
            match storage_kind {
                StorageKind::GlobalMemoryS8 => {
                    loaded = ctx.shift_right_s32(loaded, bit_offset);
                    loaded = ctx.bitfield_extract_s32(
                        loaded,
                        emitter_context::const_val(0),
                        emitter_context::const_val(8),
                    );
                }
                StorageKind::GlobalMemoryS16 => {
                    loaded = ctx.shift_right_s32(loaded, bit_offset);
                    loaded = ctx.bitfield_extract_s32(
                        loaded,
                        emitter_context::const_val(0),
                        emitter_context::const_val(16),
                    );
                }
                StorageKind::GlobalMemoryU8 => {
                    loaded = ctx.shift_right_u32(loaded, bit_offset);
                    loaded =
                        ctx.bitwise_and(loaded, emitter_context::const_val(i32::from(u8::MAX)));
                }
                StorageKind::GlobalMemoryU16 => {
                    loaded = ctx.shift_right_u32(loaded, bit_offset);
                    loaded =
                        ctx.bitwise_and(loaded, emitter_context::const_val(i32::from(u16::MAX)));
                }
                _ => {}
            }
        }

        Some(Some(loaded))
    }
}

/// Generates atomic storage operations.
///
/// Uses `add_with_storage` directly to emit 4-source storage-buffer atomics
/// (`[binding, index, offset, value]`), matching the C# convention.
fn generate_atomic_storage_op(
    ctx: &mut EmitterContext,
    target_language: TargetLanguage,
    inst: Instruction,
    binding: i32,
    word_offset: Operand,
    compare: Option<Operand>,
    value: Operand,
) -> Option<Operand> {
    let binding_op = emitter_context::const_val(binding);
    let e0 = emitter_context::const_val(0);

    match inst {
        Instruction::ATOMIC_ADD => {
            Some(ctx.atomic_add(StorageKind::StorageBuffer, binding, e0, word_offset, value))
        }
        Instruction::ATOMIC_COMPARE_AND_SWAP => {
            let cmp = compare.unwrap();
            let d = emitter_context::local();
            ctx.add_with_storage(
                Instruction::ATOMIC_COMPARE_AND_SWAP,
                StorageKind::StorageBuffer,
                Some(d),
                &[binding_op, e0, word_offset, cmp, value],
            );
            Some(d)
        }
        Instruction::ATOMIC_MAX_S32 => {
            if target_language == TargetLanguage::Spirv {
                let d = emitter_context::local();
                ctx.add_with_storage(
                    inst,
                    StorageKind::StorageBuffer,
                    Some(d),
                    &[binding_op, e0, word_offset, value],
                );
                Some(d)
            } else {
                Some(generate_atomic_cas_loop(
                    ctx,
                    word_offset,
                    binding,
                    |c, mem_value| c.i_maximum_s32(mem_value, value),
                ))
            }
        }
        Instruction::ATOMIC_MIN_S32 => {
            if target_language == TargetLanguage::Spirv {
                let d = emitter_context::local();
                ctx.add_with_storage(
                    inst,
                    StorageKind::StorageBuffer,
                    Some(d),
                    &[binding_op, e0, word_offset, value],
                );
                Some(d)
            } else {
                Some(generate_atomic_cas_loop(
                    ctx,
                    word_offset,
                    binding,
                    |c, mem_value| c.i_minimum_s32(mem_value, value),
                ))
            }
        }
        Instruction::ATOMIC_AND
        | Instruction::ATOMIC_MAX_U32
        | Instruction::ATOMIC_MIN_U32
        | Instruction::ATOMIC_OR
        | Instruction::ATOMIC_SWAP
        | Instruction::ATOMIC_XOR => {
            let d = emitter_context::local();
            ctx.add_with_storage(
                inst,
                StorageKind::StorageBuffer,
                Some(d),
                &[binding_op, e0, word_offset, value],
            );
            Some(d)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// generate_atomic_cas_loop
// ---------------------------------------------------------------------------

fn generate_atomic_cas_loop(
    ctx: &mut EmitterContext,
    word_offset: Operand,
    binding: i32,
    op_callback: impl FnOnce(&mut EmitterContext, Operand) -> Operand,
) -> Operand {
    // Hoist the initial load outside the CAS loop and feed each failed
    // `ATOMIC_COMPARE_AND_SWAP` return value back into `cur` so retries never
    // re-execute a non-coherent `OpLoad` on pre-Volta L1 caches.
    let init_value = ctx.load_binding_2(
        StorageKind::StorageBuffer,
        binding,
        emitter_context::const_val(0),
        word_offset,
    );
    let cur = emitter_context::local();
    ctx.copy_to(cur, init_value);

    let lbl_loop_head = emitter_context::label();
    let lbl_loop_end = emitter_context::label();
    ctx.mark_label(lbl_loop_head);

    let new_value = op_callback(ctx, cur);

    let cas_result = {
        let d = emitter_context::local();
        ctx.add_with_storage(
            Instruction::ATOMIC_COMPARE_AND_SWAP,
            StorageKind::StorageBuffer,
            Some(d),
            &[
                emitter_context::const_val(binding),
                emitter_context::const_val(0),
                word_offset,
                cur,
                new_value,
            ],
        );
        d
    };

    // Branch out before updating `cur` so AST expression propagation cannot
    // observe the post-update `cur` inside the loop condition.
    let cas_ok = ctx.i_compare_equal(cas_result, cur);
    ctx.branch_if_true(lbl_loop_end, cas_ok);
    ctx.copy_to(cur, cas_result);
    ctx.branch(lbl_loop_head);

    ctx.mark_label(lbl_loop_end);
    cur
}

// ---------------------------------------------------------------------------
// get_bit_offset -- inline version of HelperFunctionManager.GetBitOffset
// ---------------------------------------------------------------------------

fn get_bit_offset(ctx: &mut EmitterContext, offset: Operand) -> Operand {
    let masked = ctx.bitwise_and(offset, emitter_context::const_val(3));
    ctx.shift_left(masked, emitter_context::const_val(3))
}

// ---------------------------------------------------------------------------
// pack / unpack helpers
// ---------------------------------------------------------------------------

#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn pack_cb_slot_and_offset(cb_slot: i32, cb_offset: i32) -> u32 {
    u32::from(cb_slot as u16) | (u32::from(cb_offset as u16) << 16)
}

#[allow(clippy::cast_possible_wrap)]
const fn unpack_cb_slot_and_offset(packed: u32) -> (i32, i32) {
    ((packed & 0xFFFF) as i32, (packed >> 16) as i32)
}

fn get_function_name(base_op: &Operation, is_multi_target: bool, target_cbs: &[u32]) -> String {
    let mut name = format!("{:?}", base_op.inst);

    match base_op.storage_kind {
        StorageKind::GlobalMemoryS8 => name.push_str("S8"),
        StorageKind::GlobalMemoryS16 => name.push_str("S16"),
        StorageKind::GlobalMemoryU8 => name.push_str("U8"),
        StorageKind::GlobalMemoryU16 => name.push_str("U16"),
        _ => {}
    }

    if is_multi_target {
        name.push_str("Multi");
    }

    for &target_cb in target_cbs {
        let (slot, off) = unpack_cb_slot_and_offset(target_cb);
        let _ = write!(name, "_c{slot}o{off}");
    }

    name
}

// ---------------------------------------------------------------------------
// find_unique_base_address_cb -- address resolution
// ---------------------------------------------------------------------------

fn find_unique_base_address_cb(
    gts_ctx: &GtsContext,
    defs: Defs<'_>,
    blk_index: usize,
    global_address: Operand,
    needs_offset: bool,
) -> SearchResult {
    let global_address = defs.resolve(global_address, blk_index);

    if global_address.op_type == OperandType::ConstantBuffer {
        return get_base_address_cb_with_offset(global_address, Operand::constant(0), 0);
    }

    let mut operation = defs.defining_op(global_address);

    if operation.is_none_or(|op| op.inst != Instruction::ADD) {
        return find_base_address_cb_from_memory(gts_ctx, defs, operation, 0, needs_offset);
    }

    let op = operation.unwrap();
    let src1 = *op.source(0);
    let src2 = *op.source(1);

    let mut const_offset = 0i32;

    if (src1.op_type == OperandType::LocalVariable && src2.op_type == OperandType::Constant)
        || (src2.op_type == OperandType::LocalVariable && src1.op_type == OperandType::Constant)
    {
        let (base_addr, offset_val) = if src1.op_type == OperandType::LocalVariable {
            (defs.resolve(src1, blk_index), src2)
        } else {
            (defs.resolve(src2, blk_index), src1)
        };

        let result = get_base_address_cb_with_offset(base_addr, offset_val, 0);
        if result.found() {
            return result;
        }

        const_offset = offset_val.value;
        operation = defs.defining_op(base_addr);

        if operation.is_none_or(|op| op.inst != Instruction::ADD) {
            return find_base_address_cb_from_memory(
                gts_ctx,
                defs,
                operation,
                const_offset,
                needs_offset,
            );
        }
    }

    // If we have two possible results, we give preference to the ones from
    // the driver reserved constant buffer, as those are the ones that contain
    // the base address. If both are constant buffer, give preference to the
    // second operand, because constant buffers are always encoded as the
    // second operand, so the second operand will always be the one from the
    // last instruction.
    let op = operation.unwrap();
    let src1 = *op.source(0);
    let src2 = *op.source(1);

    if src1.op_type != OperandType::ConstantBuffer
        || (src1.op_type == OperandType::ConstantBuffer
            && src2.op_type == OperandType::ConstantBuffer)
        || (src2.op_type == OperandType::ConstantBuffer && src2.cbuf_slot() == DRIVER_RESERVED_CB)
    {
        return get_base_address_cb_with_offset(src2, src1, const_offset);
    }

    get_base_address_cb_with_offset(src1, src2, const_offset)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootCb {
    None,
    Cycle,
    Found(i32, i32),
    Ambiguous,
}

/// Depth limit of the walks for the Ampere root search. It cannot be raised, as
/// [`Trace::reached`] has one bit per level.
const MAX_WALK_DEPTH: usize = 32;

/// Number of explorations in a walk after which any known cycle is reused. The
/// result may then differ from that of exploring the cycle again, which can take
/// exponential time for loops with many entries.
const MAX_EXACT_WALK_STEPS: usize = 1 << 14;

/// Result of [`WalkState::enter`].
enum Visit<R> {
    /// The local has to be explored. [`WalkState::leave`] takes the result.
    Explore,
    /// The local leads back to one that is still being explored.
    Cycle,
    /// The local was explored before, with this result.
    Finished(R),
}

/// What the result of exploring a local depended on.
#[derive(Clone, Copy)]
struct Trace {
    /// The locals on the stack that were reached, as a mask of stack positions.
    reached: u32,
    /// Lowest depth that allows for the same exploration.
    height: usize,
}

/// A local being explored.
struct Frame {
    local: i32,
    blk_index: usize,
    generation: usize,
    trace: Trace,
}

/// A local whose exploration only led back to locals on the stack.
struct CycleResult {
    blk_index: usize,
    generation: usize,
    /// The locals on the stack that were reached.
    reached: Vec<i32>,
    /// See [`Trace::height`].
    height: usize,
}

/// State of a depth-first walk over the definitions that an address depends on.
///
/// A result other than a cycle holds for the rest of the walk. A cycle only holds
/// as long as the locals that it leads back to are on the stack, as a walk that
/// enters the loop elsewhere can get out of it. To not explore a loop again for
/// each path into it, cycles are reused when a new exploration is certain to
/// repeat the old one step by step:
/// - all locals that the old one was stopped by are on the stack. More locals on
///   the stack make no difference, as those were cycles for the old one as well.
/// - the depth limit does not cut the new one short. It did not do that to the old
///   one, as a local that is explored with a depth of 1 is never a cycle.
/// - no local that was a cycle for the old one has got another result since.
struct WalkState<R> {
    stack: Vec<Frame>,
    finished: LocalMap<R>,
    cycles: LocalMap<Vec<CycleResult>>,
    /// Incremented when cycles found so far may no longer be valid.
    generation: usize,
    steps: usize,
}

impl<R: Copy> WalkState<R> {
    fn new() -> Self {
        Self {
            stack: Vec::new(),
            finished: LocalMap::default(),
            cycles: LocalMap::default(),
            generation: 0,
            steps: 0,
        }
    }

    /// Visits `local`, as seen from block `blk_index`.
    fn enter(&mut self, local: i32, blk_index: usize, depth: usize) -> Visit<R> {
        if let Some(position) = self.position(local) {
            if let Some(frame) = self.stack.last_mut() {
                frame.trace.reached |= 1 << position;
            }
            return Visit::Cycle;
        }
        if let Some(&result) = self.finished.get(&local) {
            return Visit::Finished(result);
        }
        if let Some(trace) = self.find_cycle(local, blk_index, depth) {
            self.add_to_parent(trace);
            return Visit::Cycle;
        }
        self.steps += 1;
        self.stack.push(Frame {
            local,
            blk_index,
            generation: self.generation,
            trace: Trace {
                reached: 0,
                height: 2,
            },
        });
        Visit::Explore
    }

    /// Ends the exploration of the last local that [`Self::enter`] returned
    /// [`Visit::Explore`] for. `result` is `None` for a cycle.
    fn leave(&mut self, result: Option<R>) {
        let Some(frame) = self.stack.pop() else {
            return;
        };
        if let Some(result) = result {
            self.finished.insert(frame.local, result);
            // Cycles that lead back to a finished local are not used any more, nor
            // are those that were found through them.
            let was_cycle = self.cycles.remove(&frame.local).is_some_and(|cycles| {
                cycles.iter().any(|cycle| {
                    cycle.generation == self.generation
                        && !cycle.reached.iter().any(|l| self.finished.contains_key(l))
                })
            });
            if was_cycle {
                self.generation += 1;
            }
            return;
        }

        let trace = Trace {
            reached: frame.trace.reached & !(1 << self.stack.len()),
            height: frame.trace.height,
        };
        self.add_to_parent(trace);
        let reached = (0..self.stack.len())
            .filter(|position| trace.reached & (1 << position) != 0)
            .map(|position| self.stack[position].local)
            .collect();
        let cycles = self.cycles.entry(frame.local).or_default();
        cycles.retain(|cycle| cycle.generation == self.generation);
        cycles.push(CycleResult {
            blk_index: frame.blk_index,
            generation: frame.generation,
            reached,
            height: trace.height,
        });
    }

    fn position(&self, local: i32) -> Option<usize> {
        self.stack.iter().position(|frame| frame.local == local)
    }

    fn add_to_parent(&mut self, trace: Trace) {
        if let Some(parent) = self.stack.last_mut() {
            parent.trace.reached |= trace.reached;
            parent.trace.height = parent.trace.height.max(trace.height + 1);
        }
    }

    /// Finds a reusable cycle for `local`.
    fn find_cycle(&self, local: i32, blk_index: usize, depth: usize) -> Option<Trace> {
        let is_exact = self.steps < MAX_EXACT_WALK_STEPS;
        self.cycles.get(&local)?.iter().find_map(|cycle| {
            let same_walk = cycle.generation == self.generation
                && cycle.blk_index == blk_index
                && depth >= cycle.height;
            if is_exact && !same_walk {
                return None;
            }
            let mut reached = 0;
            for &local in &cycle.reached {
                match self.position(local) {
                    Some(position) => reached |= 1 << position,
                    None if is_exact => return None,
                    None => {}
                }
            }
            Some(Trace {
                reached,
                height: cycle.height,
            })
        })
    }
}

fn collect_ampere_hi_cbs(
    defs: Defs<'_>,
    blk_index: usize,
    opnd: Operand,
    depth: usize,
    visited: &mut LocalSet,
    out: &mut Vec<(i32, i32)>,
) {
    if depth == 0 {
        return;
    }
    let opnd = defs.resolve(opnd, blk_index);
    if opnd.op_type == OperandType::ConstantBuffer {
        let pair = (opnd.cbuf_slot(), opnd.cbuf_offset());
        if !out.contains(&pair) {
            out.push(pair);
        }
        return;
    }
    if opnd.op_type != OperandType::LocalVariable || !visited.insert(opnd.value) {
        return;
    }
    if let Some(op) = defs.defining_op(opnd) {
        match op.inst {
            Instruction::ADD | Instruction::BITWISE_OR => {
                collect_ampere_hi_cbs(defs, blk_index, *op.source(0), depth - 1, visited, out);
                collect_ampere_hi_cbs(defs, blk_index, *op.source(1), depth - 1, visited, out);
            }
            Instruction::SUBTRACT | Instruction::COPY => {
                collect_ampere_hi_cbs(defs, blk_index, *op.source(0), depth - 1, visited, out);
            }
            _ => {}
        }
    } else if let Some(phi) = defs.phi(opnd) {
        for idx in 0..phi.sources_count() {
            collect_ampere_hi_cbs(
                defs,
                phi.block(idx),
                *phi.source(idx),
                depth - 1,
                visited,
                out,
            );
        }
    }
}

/// Returns `true` when `global_address_high` references `(cb_slot, cb_offset + 1)`,
/// confirming that `(cb_slot, cb_offset)` is the low word of a 64-bit CB pointer
/// rather than a 32-bit scalar uniform offset.
fn ampere_hi_contains_cb_pair(
    defs: Defs<'_>,
    blk_index: usize,
    global_address_high: Operand,
    cb_slot: i32,
    cb_offset: i32,
) -> bool {
    let mut visited = LocalSet::default();
    let mut hi_cbs = Vec::new();
    collect_ampere_hi_cbs(
        defs,
        blk_index,
        global_address_high,
        32,
        &mut visited,
        &mut hi_cbs,
    );
    hi_cbs.contains(&(cb_slot, cb_offset + 1))
}

const fn merge_phi(a: RootCb, b: RootCb) -> RootCb {
    match (a, b) {
        (RootCb::Ambiguous, _) | (_, RootCb::Ambiguous) => RootCb::Ambiguous,
        (RootCb::Cycle | RootCb::None, x) | (x, RootCb::Cycle | RootCb::None) => x,
        (RootCb::Found(s1, o1), RootCb::Found(s2, o2)) => {
            if s1 == s2 && o1 == o2 {
                RootCb::Found(s1, o1)
            } else {
                RootCb::Ambiguous
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mark_expr_cbs(
    defs: Defs<'_>,
    blk_index: usize,
    opnd: Operand,
    depth: usize,
    visited: &mut LocalSet,
    out: &mut LocalPairSet,
) {
    if depth == 0 {
        return;
    }
    let opnd = defs.resolve(opnd, blk_index);
    if opnd.op_type == OperandType::ConstantBuffer {
        out.insert((opnd.cbuf_slot(), opnd.cbuf_offset()));
        return;
    }
    if opnd.op_type != OperandType::LocalVariable || !visited.insert(opnd.value) {
        return;
    }
    if let Some(op) = defs.defining_op(opnd) {
        match op.inst {
            Instruction::ADD | Instruction::SUBTRACT => {
                mark_expr_cbs(defs, blk_index, *op.source(0), depth - 1, visited, out);
                mark_expr_cbs(defs, blk_index, *op.source(1), depth - 1, visited, out);
            }
            Instruction::COPY => {
                mark_expr_cbs(defs, blk_index, *op.source(0), depth - 1, visited, out);
            }
            _ => {}
        }
    } else if let Some(phi) = defs.phi(opnd) {
        for idx in 0..phi.sources_count() {
            mark_expr_cbs(
                defs,
                phi.block(idx),
                *phi.source(idx),
                depth - 1,
                visited,
                out,
            );
        }
    }
}

/// Identifies constant-buffer words that are proven stride/offset deltas
/// rather than root base pointers:
/// - any CB added onto a cyclic loop-carried pointer (`phi = phi + cb`),
/// - any CB added to itself (`cb + cb`),
/// - any CB scaled by a multiply or shift.
#[allow(clippy::too_many_arguments)]
fn collect_delta_cbs(
    defs: Defs<'_>,
    blk_index: usize,
    opnd: Operand,
    depth: usize,
    state: &mut WalkState<()>,
    delta_cbs: &mut LocalPairSet,
) -> bool {
    if depth == 0 {
        return false;
    }
    let opnd = defs.resolve(opnd, blk_index);
    if opnd.op_type != OperandType::LocalVariable {
        return false;
    }
    match state.enter(opnd.value, blk_index, depth) {
        Visit::Explore => {}
        Visit::Cycle => return true,
        Visit::Finished(()) => return false,
    }

    let reaches_cycle = if let Some(op) = defs.defining_op(opnd) {
        match op.inst {
            Instruction::ADD => {
                let s0 = defs.resolve(*op.source(0), blk_index);
                let s1 = defs.resolve(*op.source(1), blk_index);
                if s0.op_type == OperandType::ConstantBuffer && s0 == s1 {
                    delta_cbs.insert((s0.cbuf_slot(), s0.cbuf_offset()));
                }
                let c0 = collect_delta_cbs(defs, blk_index, s0, depth - 1, state, delta_cbs);
                let c1 = collect_delta_cbs(defs, blk_index, s1, depth - 1, state, delta_cbs);
                if c0 && !c1 {
                    let mut vis = LocalSet::default();
                    mark_expr_cbs(defs, blk_index, s1, 16, &mut vis, delta_cbs);
                } else if c1 && !c0 {
                    let mut vis = LocalSet::default();
                    mark_expr_cbs(defs, blk_index, s0, 16, &mut vis, delta_cbs);
                }
                c0 || c1
            }
            Instruction::SUBTRACT => {
                let c0 =
                    collect_delta_cbs(defs, blk_index, *op.source(0), depth - 1, state, delta_cbs);
                if c0 {
                    let mut vis = LocalSet::default();
                    mark_expr_cbs(defs, blk_index, *op.source(1), 16, &mut vis, delta_cbs);
                }
                c0
            }
            Instruction::COPY => {
                collect_delta_cbs(defs, blk_index, *op.source(0), depth - 1, state, delta_cbs)
            }
            Instruction::MULTIPLY
            | Instruction::SHIFT_LEFT
            | Instruction::SHIFT_RIGHT_S32
            | Instruction::SHIFT_RIGHT_U32 => {
                for idx in 0..op.sources_count() {
                    let s = defs.resolve(*op.source(idx), blk_index);
                    if s.op_type == OperandType::ConstantBuffer {
                        delta_cbs.insert((s.cbuf_slot(), s.cbuf_offset()));
                    }
                }
                false
            }
            _ => false,
        }
    } else if let Some(phi) = defs.phi(opnd) {
        let mut any_cycle = false;
        for idx in 0..phi.sources_count() {
            if collect_delta_cbs(
                defs,
                phi.block(idx),
                *phi.source(idx),
                depth - 1,
                state,
                delta_cbs,
            ) {
                any_cycle = true;
            }
        }
        any_cycle
    } else {
        false
    };

    state.leave((!reaches_cycle).then_some(()));
    reaches_cycle
}

#[allow(clippy::too_many_arguments)]
fn walk_root(
    gts_ctx: &GtsContext,
    defs: Defs<'_>,
    blk_index: usize,
    opnd: Operand,
    depth: usize,
    hi_cbs: &[(i32, i32)],
    delta_cbs: &LocalPairSet,
    state: &mut WalkState<RootCb>,
) -> RootCb {
    if depth == 0 {
        return RootCb::None;
    }
    let opnd = defs.resolve(opnd, blk_index);
    if opnd.op_type == OperandType::ConstantBuffer {
        let slot = opnd.cbuf_slot();
        let off = opnd.cbuf_offset();
        if (off & 1) == 0 && !delta_cbs.contains(&(slot, off)) && hi_cbs.contains(&(slot, off + 1))
        {
            return RootCb::Found(slot, off);
        }
        return RootCb::None;
    }
    if opnd.op_type != OperandType::LocalVariable {
        return RootCb::None;
    }
    match state.enter(opnd.value, blk_index, depth) {
        Visit::Explore => {}
        Visit::Cycle => return RootCb::Cycle,
        Visit::Finished(cached) => return cached,
    }

    let res = if let Some(op) = defs.defining_op(opnd) {
        match op.inst {
            Instruction::ADD => {
                let s0 = defs.resolve(*op.source(0), blk_index);
                let s1 = defs.resolve(*op.source(1), blk_index);
                let cb0 = s0.op_type == OperandType::ConstantBuffer;
                let cb1 = s1.op_type == OperandType::ConstantBuffer;
                match (cb0, cb1) {
                    (false, true) => {
                        // Recurse into the non-CB operand FIRST so a pointer
                        // chain (`phi + delta_cb` or `(base + off) + delta_cb`)
                        // resolves to the root base pointer and ignores the
                        // trailing CB delta.
                        let r0 = walk_root(
                            gts_ctx,
                            defs,
                            blk_index,
                            s0,
                            depth - 1,
                            hi_cbs,
                            delta_cbs,
                            state,
                        );
                        match r0 {
                            RootCb::None => walk_root(
                                gts_ctx,
                                defs,
                                blk_index,
                                s1,
                                depth - 1,
                                hi_cbs,
                                delta_cbs,
                                state,
                            ),
                            other => other,
                        }
                    }
                    (true, false) => {
                        let r1 = walk_root(
                            gts_ctx,
                            defs,
                            blk_index,
                            s1,
                            depth - 1,
                            hi_cbs,
                            delta_cbs,
                            state,
                        );
                        match r1 {
                            RootCb::None => walk_root(
                                gts_ctx,
                                defs,
                                blk_index,
                                s0,
                                depth - 1,
                                hi_cbs,
                                delta_cbs,
                                state,
                            ),
                            other => other,
                        }
                    }
                    _ => {
                        let r0 = walk_root(
                            gts_ctx,
                            defs,
                            blk_index,
                            s0,
                            depth - 1,
                            hi_cbs,
                            delta_cbs,
                            state,
                        );
                        let r1 = walk_root(
                            gts_ctx,
                            defs,
                            blk_index,
                            s1,
                            depth - 1,
                            hi_cbs,
                            delta_cbs,
                            state,
                        );
                        match (r0, r1) {
                            (RootCb::Cycle, _) | (_, RootCb::Cycle) => RootCb::Cycle,
                            (RootCb::Ambiguous, _) | (_, RootCb::Ambiguous) => RootCb::Ambiguous,
                            (RootCb::None, x) | (x, RootCb::None) => x,
                            (RootCb::Found(a, b), RootCb::Found(c, d)) => {
                                if a == c && b == d {
                                    RootCb::Found(a, b)
                                } else {
                                    RootCb::Ambiguous
                                }
                            }
                        }
                    }
                }
            }
            Instruction::SUBTRACT | Instruction::COPY => walk_root(
                gts_ctx,
                defs,
                blk_index,
                *op.source(0),
                depth - 1,
                hi_cbs,
                delta_cbs,
                state,
            ),
            _ => {
                let mem = find_base_address_cb_from_memory(gts_ctx, defs, Some(op), 0, false);
                if mem.found()
                    && !delta_cbs.contains(&(mem.sb_cb_slot, mem.sb_cb_offset))
                    && hi_cbs.contains(&(mem.sb_cb_slot, mem.sb_cb_offset + 1))
                {
                    RootCb::Found(mem.sb_cb_slot, mem.sb_cb_offset)
                } else {
                    RootCb::None
                }
            }
        }
    } else if let Some(phi) = defs.phi(opnd) {
        let mut acc = RootCb::Cycle;
        for idx in 0..phi.sources_count() {
            let r = walk_root(
                gts_ctx,
                defs,
                phi.block(idx),
                *phi.source(idx),
                depth - 1,
                hi_cbs,
                delta_cbs,
                state,
            );
            acc = merge_phi(acc, r);
            if acc == RootCb::Ambiguous {
                break;
            }
        }
        acc
    } else {
        RootCb::None
    };

    state.leave((res != RootCb::Cycle).then_some(res));
    res
}

/// Traces an Ampere 64-bit address `(lo, hi)` back to its **root** 64-bit
/// constant-buffer base pointer `(cb[s][o], cb[s][o+1])`, skipping 64-bit CB
/// stride/delta words added on top of an already-based pointer or on loop-Phi
/// back-edges (e.g. DLSS 3x3 conv `phi = Phi(c0[0x58] + off, phi + c0[0x84..])`).
fn find_root_base_address_cb_ampere(
    gts_ctx: &GtsContext,
    defs: Defs<'_>,
    blk_index: usize,
    global_address: Operand,
    global_address_high: Operand,
) -> RootCb {
    let mut hi_visited = LocalSet::default();
    let mut hi_cbs = Vec::new();
    collect_ampere_hi_cbs(
        defs,
        blk_index,
        global_address_high,
        32,
        &mut hi_visited,
        &mut hi_cbs,
    );
    if hi_cbs.is_empty() {
        return RootCb::None;
    }

    let mut delta_cbs = LocalPairSet::default();
    collect_delta_cbs(
        defs,
        blk_index,
        global_address,
        MAX_WALK_DEPTH,
        &mut WalkState::new(),
        &mut delta_cbs,
    );

    walk_root(
        gts_ctx,
        defs,
        blk_index,
        global_address,
        MAX_WALK_DEPTH,
        &hi_cbs,
        &delta_cbs,
        &mut WalkState::new(),
    )
}

/// Deep recursive search over nested `ADD` / `SUBTRACT` / `COPY` chains (common
/// in Ampere shaders that add multiple uniform/register offsets to a 64-bit
/// constant-buffer base address). Uses the high 32-bit address operand (when
/// available) to disambiguate the true 64-bit base pointer `(cb[s][o], cb[s][o+1])`
/// from any scalar uniform offsets added to the low word.
fn find_unique_base_address_cb_deep(
    gts_ctx: &GtsContext,
    defs: Defs<'_>,
    blk_index: usize,
    global_address: Operand,
    global_address_high: Option<Operand>,
) -> SearchResult {
    #[allow(clippy::too_many_arguments)]
    fn collect_cb_candidates(
        gts_ctx: &GtsContext,
        defs: Defs<'_>,
        blk_index: usize,
        opnd: Operand,
        depth: usize,
        allow_odd: bool,
        visited: &mut LocalSet,
        out: &mut Vec<(i32, i32)>,
    ) {
        if depth == 0 {
            return;
        }
        let opnd = defs.resolve(opnd, blk_index);
        if opnd.op_type == OperandType::ConstantBuffer {
            let slot = opnd.cbuf_slot();
            let off = opnd.cbuf_offset();
            if (allow_odd || (off & 1) == 0) && !out.contains(&(slot, off)) {
                out.push((slot, off));
            }
            return;
        }
        if opnd.op_type != OperandType::LocalVariable || !visited.insert(opnd.value) {
            return;
        }
        if let Some(op) = defs.defining_op(opnd) {
            match op.inst {
                Instruction::ADD => {
                    collect_cb_candidates(
                        gts_ctx,
                        defs,
                        blk_index,
                        *op.source(0),
                        depth - 1,
                        allow_odd,
                        visited,
                        out,
                    );
                    collect_cb_candidates(
                        gts_ctx,
                        defs,
                        blk_index,
                        *op.source(1),
                        depth - 1,
                        allow_odd,
                        visited,
                        out,
                    );
                }
                Instruction::SUBTRACT | Instruction::COPY => {
                    collect_cb_candidates(
                        gts_ctx,
                        defs,
                        blk_index,
                        *op.source(0),
                        depth - 1,
                        allow_odd,
                        visited,
                        out,
                    );
                }
                _ => {
                    if !allow_odd {
                        let mem =
                            find_base_address_cb_from_memory(gts_ctx, defs, Some(op), 0, false);
                        if mem.found() {
                            let pair = (mem.sb_cb_slot, mem.sb_cb_offset);
                            if !out.contains(&pair) {
                                out.push(pair);
                            }
                        }
                    }
                }
            }
        } else if let Some(phi) = defs.phi(opnd) {
            for idx in 0..phi.sources_count() {
                collect_cb_candidates(
                    gts_ctx,
                    defs,
                    phi.block(idx),
                    *phi.source(idx),
                    depth - 1,
                    allow_odd,
                    visited,
                    out,
                );
            }
        }
    }

    let mut lo_visited = LocalSet::default();
    let mut lo_cbs = Vec::new();
    collect_cb_candidates(
        gts_ctx,
        defs,
        blk_index,
        global_address,
        24,
        false,
        &mut lo_visited,
        &mut lo_cbs,
    );
    if lo_cbs.is_empty() {
        return SearchResult::NOT_FOUND;
    }

    // Disambiguate and verify cbuf candidates using the high 32-bit address word:
    // a 64-bit SSBO pointer at `(slot, off)` MUST have its upper half at `(slot, off + 1)`.
    // Never accept a lone scalar cbuf offset whose upper word is absent from `hi`.
    if let Some(hi) = global_address_high {
        let mut hi_visited = LocalSet::default();
        let mut hi_cbs = Vec::new();
        collect_cb_candidates(
            gts_ctx,
            defs,
            blk_index,
            hi,
            24,
            true,
            &mut hi_visited,
            &mut hi_cbs,
        );
        let matched: Vec<(i32, i32)> = lo_cbs
            .iter()
            .copied()
            .filter(|&(slot, off)| hi_cbs.contains(&(slot, off + 1)))
            .collect();
        if matched.len() == 1 {
            return SearchResult::new(matched[0].0, matched[0].1);
        }
        return SearchResult::NOT_FOUND;
    }

    if lo_cbs.len() == 1 && lo_cbs[0].0 == DRIVER_RESERVED_CB {
        return SearchResult::new(lo_cbs[0].0, lo_cbs[0].1);
    }
    SearchResult::NOT_FOUND
}

fn find_base_address_cb_from_memory(
    gts_ctx: &GtsContext,
    defs: Defs<'_>,
    operation: Option<&Operation>,
    const_offset: i32,
    needs_offset: bool,
) -> SearchResult {
    if let Some(op) = operation {
        if let Some((mem_type, base_offset, co)) = try_get_memory_offsets(defs, op) {
            if let Some(result) = gts_ctx.try_get_memory_target_cb(mem_type, base_offset, co) {
                // Without an offset, the one in the storage buffer is computed from the
                // full address, which includes the constant already.
                let Some(offset) = result.offset else {
                    return if needs_offset {
                        SearchResult::NOT_FOUND
                    } else {
                        result
                    };
                };
                return SearchResult::with_offset(
                    result.sb_cb_slot,
                    result.sb_cb_offset,
                    offset,
                    result.const_offset.wrapping_add(const_offset),
                );
            }
        }
    }
    SearchResult::NOT_FOUND
}

fn get_base_address_cb_with_offset(
    base_address: Operand,
    offset: Operand,
    const_offset: i32,
) -> SearchResult {
    if base_address.op_type == OperandType::ConstantBuffer {
        let sb_cb_slot = base_address.cbuf_slot();
        let sb_cb_offset = base_address.cbuf_offset();

        // Require the offset to be aligned to 1 word (64 bits).
        if (sb_cb_offset & 1) == 0 {
            return SearchResult::with_offset(sb_cb_slot, sb_cb_offset, offset, const_offset);
        }
    }
    SearchResult::NOT_FOUND
}

// ---------------------------------------------------------------------------
// Memory offset helpers (local/shared memory base address tracking)
// ---------------------------------------------------------------------------

fn try_get_memory_offsets(
    defs: Defs<'_>,
    operation: &Operation,
) -> Option<(LsMemoryType, Operand, i32)> {
    if matches!(operation.inst, Instruction::LOAD | Instruction::STORE) {
        if operation.storage_kind == StorageKind::SharedMemory {
            return try_get_shared_memory_offsets(defs, operation);
        }
        if operation.storage_kind == StorageKind::LocalMemory {
            return try_get_local_memory_offset(operation);
        }
    }
    None
}

fn try_get_shared_memory_offsets(
    defs: Defs<'_>,
    operation: &Operation,
) -> Option<(LsMemoryType, Operand, i32)> {
    // The byte offset is right shifted by 2 to get the 32-bit word offset,
    // so we want to get the byte offset back, since each one of those word
    // offsets are a new "local variable" which will not match.
    let shift_op = defs.defining_op(*operation.source(1))?;

    if shift_op.inst != Instruction::SHIFT_RIGHT_U32
        || shift_op.source(1).op_type != OperandType::Constant
        || shift_op.source(1).value != 2
    {
        return None;
    }

    let mut base_offset = *shift_op.source(0);
    let mut const_offset = 0i32;

    // Check if we have a constant offset being added to the base offset.
    if let Some(add_op) = defs.defining_op(base_offset) {
        if add_op.inst == Instruction::ADD {
            let s1 = *add_op.source(0);
            let s2 = *add_op.source(1);
            if s1.op_type == OperandType::Constant && s2.op_type == OperandType::LocalVariable {
                const_offset = s1.value;
                base_offset = s2;
            } else if s1.op_type == OperandType::LocalVariable
                && s2.op_type == OperandType::Constant
            {
                base_offset = s1;
                const_offset = s2.value;
            }
        }
    }

    if base_offset.op_type == OperandType::LocalVariable {
        Some((LsMemoryType::Shared, base_offset, const_offset))
    } else {
        None
    }
}

fn try_get_local_memory_offset(operation: &Operation) -> Option<(LsMemoryType, Operand, i32)> {
    let offset = *operation.source(1);
    if offset.op_type == OperandType::Constant {
        Some((LsMemoryType::Local, offset, offset.value))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Def chain helpers
// ---------------------------------------------------------------------------

/// The pass's equivalent of the C# `Operand.AsgOp` back-reference: the position
/// of the node defining every SSA local, plus the edits still to be applied.
///
/// A replacement node takes the place of the global memory operation at once.
/// Insertions and removals wait until [`Self::apply_edits`], so that positions
/// stay valid during the pass and each block is rebuilt only once.
struct DefMap {
    /// `(block_index, op_index)` of the definition by local id.
    positions: LocalMap<(usize, usize)>,
    /// Operations to insert, in the order of their final positions.
    insertions: Vec<Insertion>,
    /// Index into [`Self::insertions`] of the operation defining a local.
    inserted_defs: LocalMap<usize>,
    /// `(block_index, op_index)` of the nodes to remove, in ascending order.
    removals: Vec<(usize, usize)>,
}

/// An operation to insert before the node at `(blk_index, op_index)`.
struct Insertion {
    blk_index: usize,
    op_index: usize,
    operation: Operation,
}

impl DefMap {
    fn build(blocks: &[BasicBlock]) -> Self {
        let mut positions = LocalMap::default();
        for (blk_index, block) in blocks.iter().enumerate() {
            for (op_index, node) in block.operations.iter().enumerate() {
                // `as_operation` also yields the inner op of a texture node,
                // mirroring C# where `TextureOperation : Operation` makes the
                // `AsgOp as Operation` cast succeed for texture defs.
                // C# sets `AsgOp` on every destination operand.
                let dests = match node {
                    IrNode::Phi(phi) => phi.dest.as_slice(),
                    _ => node.as_operation().map_or(&[][..], |op| &op.dests),
                };
                for dest in dests {
                    if dest.op_type == OperandType::LocalVariable {
                        positions.insert(dest.value, (blk_index, op_index));
                    }
                }
            }
        }
        Self {
            positions,
            insertions: Vec::new(),
            inserted_defs: LocalMap::default(),
            removals: Vec::new(),
        }
    }

    /// Queues `operation` for insertion before the node at the given position.
    /// Positions must not decrease from one call to the next.
    fn insert_before(&mut self, blk_index: usize, op_index: usize, operation: Operation) {
        if let Some(dest) = operation.dest() {
            self.inserted_defs.insert(dest.value, self.insertions.len());
        }
        self.insertions.push(Insertion {
            blk_index,
            op_index,
            operation,
        });
    }

    /// Queues the node at the given position for removal. Positions must
    /// increase from one call to the next.
    fn remove(&mut self, blk_index: usize, op_index: usize) {
        self.removals.push((blk_index, op_index));
    }

    /// Applies all queued insertions and removals.
    fn apply_edits(self, blocks: &mut [BasicBlock]) {
        let mut insertions = self.insertions.into_iter().peekable();
        let mut removals = self.removals.into_iter().peekable();
        for (blk_index, block) in blocks.iter_mut().enumerate() {
            if insertions.peek().is_none_or(|i| i.blk_index != blk_index)
                && removals.peek().is_none_or(|r| r.0 != blk_index)
            {
                continue;
            }
            let old = std::mem::take(&mut block.operations);
            block.operations.reserve(old.len());
            for (op_index, node) in old.into_iter().enumerate() {
                let position = (blk_index, op_index);
                while let Some(insertion) =
                    insertions.next_if(|i| (i.blk_index, i.op_index) == position)
                {
                    block.operations.push(IrNode::Op(insertion.operation));
                }
                if removals.next_if_eq(&position).is_none() {
                    block.operations.push(node);
                }
            }
        }
    }
}

/// The function being rewritten, as seen by the address tracing helpers.
#[derive(Clone, Copy)]
struct Defs<'a> {
    blocks: &'a [BasicBlock],
    map: &'a DefMap,
}

impl<'a> Defs<'a> {
    const fn new(blocks: &'a [BasicBlock], map: &'a DefMap) -> Self {
        Self { blocks, map }
    }

    /// The operation at the given position.
    fn operation_at(self, blk_index: usize, op_index: usize) -> &'a Operation {
        self.blocks[blk_index].operations[op_index]
            .as_operation()
            .unwrap()
    }

    fn node(self, operand: Operand) -> Option<&'a IrNode> {
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        let &(blk_index, op_index) = self.map.positions.get(&operand.value)?;
        Some(&self.blocks[blk_index].operations[op_index])
    }

    /// C# `operand.AsgOp as Operation`: the defining operation, or `None`
    /// when the operand is not a local or is defined by a phi node.
    ///
    /// Unlike [`DefLookup::operation`], this also accepts the secondary
    /// destinations of an operation, and does not know the operations inserted
    /// by the pass.
    fn defining_op(self, operand: Operand) -> Option<&'a Operation> {
        self.node(operand)?.as_operation()
    }

    /// C# `operand.AsgOp as PhiNode`: the defining phi node, if any.
    fn phi(self, operand: Operand) -> Option<&'a PhiNode> {
        phi_def(self.node(operand)?, operand)
    }

    /// Resolves copies, selects and phi nodes as seen from block `blk_index`.
    fn resolve(self, operand: Operand, blk_index: usize) -> Operand {
        utils::find_last_operation_indexed(operand, &self, blk_index, true)
    }
}

impl DefLookup for Defs<'_> {
    fn blocks(&self) -> &[BasicBlock] {
        self.blocks
    }

    fn operation(&self, operand: Operand) -> Option<&Operation> {
        if let Some(node) = self.node(operand) {
            return primary_def(node, operand);
        }
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        let &index = self.map.inserted_defs.get(&operand.value)?;
        Some(&self.map.insertions[index].operation)
    }

    fn phi(&self, operand: Operand) -> Option<&PhiNode> {
        Defs::phi(*self, operand)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::descriptors::SetBindingPair;
    use crate::enums::{SamplerType, ShaderStage};
    use crate::ir::IoVariable;
    use crate::translation::optimizations::def_index::random_ir::{BLOCK_COUNT, Graph, Rng};

    /// Explorations after which [`Uncached`] gives up on a graph.
    const MAX_UNCACHED_STEPS: usize = 100_000;

    /// The walks of the Ampere root search without [`WalkState`]. They remember
    /// all results but cycles, which they explore again on each visit.
    struct Uncached<'a> {
        gts_ctx: &'a GtsContext,
        defs: Defs<'a>,
        stack: Vec<i32>,
        steps: usize,
    }

    impl Uncached<'_> {
        /// Returns `true` if the walk has to be given up.
        fn push(&mut self, local: i32) -> bool {
            self.stack.push(local);
            self.steps += 1;
            self.steps > MAX_UNCACHED_STEPS
        }

        fn delta_cbs(
            &mut self,
            blk_index: usize,
            opnd: Operand,
            depth: usize,
            finished: &mut LocalSet,
            delta_cbs: &mut LocalPairSet,
        ) -> bool {
            if depth == 0 {
                return false;
            }
            let defs = self.defs;
            let opnd = defs.resolve(opnd, blk_index);
            if opnd.op_type != OperandType::LocalVariable {
                return false;
            }
            if self.stack.contains(&opnd.value) {
                return true;
            }
            if finished.contains(&opnd.value) || self.push(opnd.value) {
                return false;
            }

            let mut walk = |blk_index, opnd, delta_cbs: &mut LocalPairSet| {
                self.delta_cbs(blk_index, opnd, depth - 1, finished, delta_cbs)
            };
            let mark = |opnd, delta_cbs: &mut LocalPairSet| {
                let mut visited = LocalSet::default();
                mark_expr_cbs(defs, blk_index, opnd, 16, &mut visited, delta_cbs);
            };
            let is_cycle = if let Some(op) = defs.defining_op(opnd) {
                match op.inst {
                    Instruction::ADD => {
                        let s0 = defs.resolve(*op.source(0), blk_index);
                        let s1 = defs.resolve(*op.source(1), blk_index);
                        if s0.op_type == OperandType::ConstantBuffer && s0 == s1 {
                            delta_cbs.insert((s0.cbuf_slot(), s0.cbuf_offset()));
                        }
                        let c0 = walk(blk_index, s0, delta_cbs);
                        let c1 = walk(blk_index, s1, delta_cbs);
                        if c0 && !c1 {
                            mark(s1, delta_cbs);
                        } else if c1 && !c0 {
                            mark(s0, delta_cbs);
                        }
                        c0 || c1
                    }
                    Instruction::SUBTRACT => {
                        let c0 = walk(blk_index, *op.source(0), delta_cbs);
                        if c0 {
                            mark(*op.source(1), delta_cbs);
                        }
                        c0
                    }
                    Instruction::COPY => walk(blk_index, *op.source(0), delta_cbs),
                    Instruction::MULTIPLY
                    | Instruction::SHIFT_LEFT
                    | Instruction::SHIFT_RIGHT_S32
                    | Instruction::SHIFT_RIGHT_U32 => {
                        for source in &op.sources {
                            let s = defs.resolve(*source, blk_index);
                            if s.op_type == OperandType::ConstantBuffer {
                                delta_cbs.insert((s.cbuf_slot(), s.cbuf_offset()));
                            }
                        }
                        false
                    }
                    _ => false,
                }
            } else if let Some(phi) = defs.phi(opnd) {
                let mut is_cycle = false;
                for idx in 0..phi.sources_count() {
                    is_cycle |= walk(phi.block(idx), *phi.source(idx), delta_cbs);
                }
                is_cycle
            } else {
                false
            };

            self.stack.pop();
            if !is_cycle {
                finished.insert(opnd.value);
            }
            is_cycle
        }

        fn root(
            &mut self,
            blk_index: usize,
            opnd: Operand,
            depth: usize,
            cbs: (&[(i32, i32)], &LocalPairSet),
            finished: &mut LocalMap<RootCb>,
        ) -> RootCb {
            if depth == 0 {
                return RootCb::None;
            }
            let defs = self.defs;
            let gts_ctx = self.gts_ctx;
            let is_root =
                |slot, off| !cbs.1.contains(&(slot, off)) && cbs.0.contains(&(slot, off + 1));
            let opnd = defs.resolve(opnd, blk_index);
            if opnd.op_type == OperandType::ConstantBuffer {
                let (slot, off) = (opnd.cbuf_slot(), opnd.cbuf_offset());
                return if (off & 1) == 0 && is_root(slot, off) {
                    RootCb::Found(slot, off)
                } else {
                    RootCb::None
                };
            }
            if opnd.op_type != OperandType::LocalVariable {
                return RootCb::None;
            }
            if self.stack.contains(&opnd.value) {
                return RootCb::Cycle;
            }
            if let Some(&result) = finished.get(&opnd.value) {
                return result;
            }
            if self.push(opnd.value) {
                return RootCb::None;
            }

            let mut walk = |blk_index, opnd| self.root(blk_index, opnd, depth - 1, cbs, finished);
            let result = if let Some(op) = defs.defining_op(opnd) {
                match op.inst {
                    Instruction::ADD => {
                        let s0 = defs.resolve(*op.source(0), blk_index);
                        let s1 = defs.resolve(*op.source(1), blk_index);
                        let is_cb0 = s0.op_type == OperandType::ConstantBuffer;
                        let is_cb1 = s1.op_type == OperandType::ConstantBuffer;
                        if is_cb0 == is_cb1 {
                            match (walk(blk_index, s0), walk(blk_index, s1)) {
                                (RootCb::Cycle, _) | (_, RootCb::Cycle) => RootCb::Cycle,
                                (RootCb::None, x) | (x, RootCb::None) => x,
                                (x, y) if x == y => x,
                                _ => RootCb::Ambiguous,
                            }
                        } else {
                            let (cb, other) = if is_cb0 { (s0, s1) } else { (s1, s0) };
                            match walk(blk_index, other) {
                                RootCb::None => walk(blk_index, cb),
                                other => other,
                            }
                        }
                    }
                    Instruction::SUBTRACT | Instruction::COPY => walk(blk_index, *op.source(0)),
                    _ => {
                        let mem =
                            find_base_address_cb_from_memory(gts_ctx, defs, Some(op), 0, false);
                        if mem.found() && is_root(mem.sb_cb_slot, mem.sb_cb_offset) {
                            RootCb::Found(mem.sb_cb_slot, mem.sb_cb_offset)
                        } else {
                            RootCb::None
                        }
                    }
                }
            } else if let Some(phi) = defs.phi(opnd) {
                let mut merged = RootCb::Cycle;
                for idx in 0..phi.sources_count() {
                    let source = walk(phi.block(idx), *phi.source(idx));
                    merged = merge_phi(merged, source);
                    if merged == RootCb::Ambiguous {
                        break;
                    }
                }
                merged
            } else {
                RootCb::None
            };

            self.stack.pop();
            if result != RootCb::Cycle {
                finished.insert(opnd.value, result);
            }
            result
        }
    }

    /// Number of explorations by the walks from the same addresses.
    #[derive(Default)]
    struct Steps {
        uncached: usize,
        cached: usize,
    }

    /// Runs both walks from `opnd`, and checks that they agree on everything.
    /// Returns `None` if the uncached walk was given up.
    fn compare_walks(
        gts_ctx: &GtsContext,
        defs: Defs<'_>,
        blk_index: usize,
        opnd: Operand,
        hi_cbs: &[(i32, i32)],
        excluded: Option<&LocalPairSet>,
        steps: &mut Steps,
    ) -> Option<RootCb> {
        let mut uncached = Uncached {
            gts_ctx,
            defs,
            stack: Vec::new(),
            steps: 0,
        };
        let mut finished = LocalSet::default();
        let mut expected = LocalPairSet::default();
        let is_cycle = uncached.delta_cbs(
            blk_index,
            opnd,
            MAX_WALK_DEPTH,
            &mut finished,
            &mut expected,
        );
        if uncached.steps > MAX_UNCACHED_STEPS {
            return None;
        }

        let mut state = WalkState::new();
        let mut delta_cbs = LocalPairSet::default();
        assert_eq!(
            collect_delta_cbs(
                defs,
                blk_index,
                opnd,
                MAX_WALK_DEPTH,
                &mut state,
                &mut delta_cbs
            ),
            is_cycle
        );
        assert_eq!(delta_cbs, expected);
        assert_eq!(state.finished.into_keys().collect::<LocalSet>(), finished);
        assert!(state.steps <= uncached.steps && state.steps < MAX_EXACT_WALK_STEPS);
        steps.cached += state.steps;
        steps.uncached += uncached.steps;

        uncached.steps = 0;
        let delta_cbs = excluded.unwrap_or(&delta_cbs);
        let mut finished = LocalMap::default();
        let expected = uncached.root(
            blk_index,
            opnd,
            MAX_WALK_DEPTH,
            (hi_cbs, delta_cbs),
            &mut finished,
        );
        if uncached.steps > MAX_UNCACHED_STEPS {
            return None;
        }

        let mut state = WalkState::new();
        let root = walk_root(
            gts_ctx,
            defs,
            blk_index,
            opnd,
            MAX_WALK_DEPTH,
            hi_cbs,
            delta_cbs,
            &mut state,
        );
        assert_eq!(root, expected);
        assert_eq!(state.finished, finished);
        assert!(state.steps <= uncached.steps && state.steps < MAX_EXACT_WALK_STEPS);
        steps.cached += state.steps;
        steps.uncached += uncached.steps;
        Some(root)
    }

    #[test]
    fn cached_walks_match_uncached_walks_on_random_graphs() {
        // Pointers that were stored in local memory.
        let mut gts_ctx = GtsContext::new();
        for offset in [1, 2] {
            gts_ctx.add_memory_target_cb(
                LsMemoryType::Local,
                Operand::constant(offset),
                offset,
                pack_cb_slot_and_offset(0, offset * 2),
                SearchResult::new(0, offset * 2),
            );
        }

        let mut steps = Steps::default();
        let mut given_up = 0;
        // None, cycle, found and ambiguous.
        let mut results = [0; 4];
        for seed in 0..10_000 {
            let mut rng = Rng::new(seed);
            let graph = Graph::new(&mut rng);
            let def_map = DefMap::build(&graph.blocks);
            let defs = Defs::new(&graph.blocks, &def_map);
            let mut pick_cbs = |offset: i32, share: usize| -> Vec<(i32, i32)> {
                let words = (0..8).map(|i| (i / 4, i % 4 * 2 + offset));
                words.filter(|_| rng.below(8) < share).collect()
            };
            let hi_cbs = pick_cbs(1, 6);
            // The actual delta words leave few roots to be found in such graphs.
            let excluded = pick_cbs(0, 2).into_iter().collect();
            for walk in 0..6 {
                let blk_index = rng.below(BLOCK_COUNT);
                let opnd = rng.pick(&graph.values);
                let result = compare_walks(
                    &gts_ctx,
                    defs,
                    blk_index,
                    opnd,
                    &hi_cbs,
                    (walk % 3 != 0).then_some(&excluded),
                    &mut steps,
                );
                match result {
                    None => given_up += 1,
                    Some(RootCb::None) => results[0] += 1,
                    Some(RootCb::Cycle) => results[1] += 1,
                    Some(RootCb::Found(..)) => results[2] += 1,
                    Some(RootCb::Ambiguous) => results[3] += 1,
                }
            }
        }
        assert!(results.iter().all(|&count| count > 1000), "{results:?}");
        assert!(given_up < 100, "{given_up} walks were not compared");
        assert!(steps.cached * 2 < steps.uncached);
    }

    #[test]
    fn walks_through_loops_do_not_follow_all_paths() {
        const LEVELS: usize = 14;

        let add = |dest, a, b| {
            let sources = vec![a, b];
            IrNode::Op(Operation::with_dest(Instruction::ADD, Some(dest), sources))
        };
        let pointer = |level: usize| Operand::local(level as i32);
        let stepped = |level: usize, side: usize| Operand::local((100 + level * 2 + side) as i32);
        let stride =
            |level: usize, side: usize| Operand::from_cbuf(0, (0x80 + level * 4 + side * 2) as i32);

        // A loop where one of two strides is added at each level.
        let mut blocks: Vec<_> = (0..3).map(BasicBlock::with_index).collect();
        for level in 0..LEVELS {
            let mut phi = PhiNode::new(pointer(level + 1));
            for (side, block) in blocks.iter_mut().take(2).enumerate() {
                let dest = stepped(level, side);
                let node = add(dest, pointer(level), stride(level, side));
                block.operations.push(node);
                phi.add_source(side, dest);
            }
            blocks[2].operations.push(IrNode::Phi(phi));
        }
        let hi_cbs = [(0, 0x59)];
        let base = Operand::from_cbuf(0, 0x58);
        // Each level is seen from the two blocks that add to it.
        let max_steps = LEVELS * 4 + 1;

        // The base is where the loop starts, or is added on each iteration as well.
        // The first walk only finds cycles in both cases, the second one only in
        // the latter.
        let mut entry = PhiNode::new(pointer(0));
        entry.add_source(0, base);
        entry.add_source(2, pointer(LEVELS));
        for (first, expected) in [
            (IrNode::Phi(entry), RootCb::Found(0, 0x58)),
            (add(pointer(0), pointer(LEVELS), base), RootCb::Cycle),
        ] {
            blocks[0].operations.insert(0, first);
            let def_map = DefMap::build(&blocks);
            let defs = Defs::new(&blocks, &def_map);

            let mut state = WalkState::new();
            let mut delta_cbs = LocalPairSet::default();
            let start = pointer(LEVELS);
            assert!(collect_delta_cbs(
                defs,
                2,
                start,
                MAX_WALK_DEPTH,
                &mut state,
                &mut delta_cbs
            ));
            assert!(state.steps <= max_steps, "{} steps", state.steps);
            for level in 0..LEVELS {
                for side in 0..2 {
                    let stride = stride(level, side);
                    assert!(delta_cbs.contains(&(0, stride.cbuf_offset())));
                }
            }

            let mut state = WalkState::new();
            let root = walk_root(
                &GtsContext::new(),
                defs,
                2,
                start,
                MAX_WALK_DEPTH,
                &hi_cbs,
                &delta_cbs,
                &mut state,
            );
            assert_eq!(root, expected);
            assert!(state.steps <= max_steps, "{} steps", state.steps);
            blocks[0].operations.remove(0);
        }
    }

    struct TestGpuAccessor {
        supports_bda: bool,
    }

    impl GpuAccessor for TestGpuAccessor {
        fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
            &[]
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index + 1)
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
            0
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            0
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            0
        }

        fn query_host_supports_buffer_device_address(&self) -> bool {
            self.supports_bda
        }
    }

    /// A function after the pass.
    struct Lowered {
        operations: Vec<IrNode>,
        /// Names and arguments of all called functions, along with the results.
        calls: Vec<(String, Vec<Operand>, Vec<Operand>)>,
        storage_buffers: usize,
    }

    impl Lowered {
        fn called_names(&self) -> Vec<&str> {
            self.calls.iter().map(|call| call.0.as_str()).collect()
        }

        /// Instructions and storage kinds of all operations.
        fn kinds(&self) -> Vec<(Instruction, StorageKind)> {
            let operations = self.operations.iter().filter_map(IrNode::as_operation);
            operations.map(|op| (op.inst, op.storage_kind)).collect()
        }

        /// Splits an address into a value and the sum of the constants added to it.
        fn split_address(&self, address: Operand) -> (Operand, i32) {
            let mut operations = self.operations.iter().filter_map(IrNode::as_operation);
            let add = operations.find(|op| op.inst == Instruction::ADD && op.dests == [address]);
            add.map_or((address, 0), |add| {
                let (base, offset) = self.split_address(*add.source(0));
                (base, offset + add.source(1).value)
            })
        }
    }

    /// Runs the pass on a single block of Ampere code. All values must be locals that
    /// are written once.
    fn lower(ctx: EmitterContext, supports_bda: bool) -> Lowered {
        let stage = ShaderStage::Compute;
        let gpu_accessor = Arc::new(TestGpuAccessor { supports_bda });
        let mut manager = ResourceManager::new(stage, gpu_accessor.clone(), None);
        let mut hfm = HelperFunctionManager::new(Vec::new(), stage);
        let mut blocks = vec![BasicBlock::with_index(0)];
        blocks[0].operations = ctx.get_operations();
        run_pass(
            &mut hfm,
            &mut blocks,
            &mut manager,
            gpu_accessor.as_ref(),
            TargetLanguage::Spirv,
            true,
        );

        let functions = hfm.into_function_list();
        let operations = blocks.remove(0).operations;
        let find_ops = |inst| {
            let operations = operations.iter().filter_map(IrNode::as_operation);
            operations.filter(move |op| op.inst == inst)
        };
        // Results of scalar calls are copied to the destination of the load.
        let find_copy = |&dest: &Operand| {
            find_ops(Instruction::COPY)
                .find(|copy| *copy.source(0) == dest)
                .map_or(dest, |copy| copy.dests[0])
        };
        let calls = find_ops(Instruction::CALL)
            .map(|op| {
                let name = functions[op.source(0).value as usize].name.clone();
                let dests = op.dests.iter().map(find_copy).collect();
                (name, op.sources[1..].to_vec(), dests)
            })
            .collect();
        for inst in [Instruction::LOAD, Instruction::STORE] {
            assert!(find_ops(inst).all(|op| !is_global_memory(op.storage_kind)));
        }
        Lowered {
            operations,
            calls,
            storage_buffers: manager.get_storage_buffer_descriptors().len(),
        }
    }

    /// Emits an address that cannot be traced to a storage buffer.
    fn unknown_address(ctx: &mut EmitterContext) -> (Operand, Operand) {
        let variable = Operand::constant(IoVariable::GlobalId as i32);
        let load =
            |index| ctx.load_io_indexed(StorageKind::Input, &[variable, Operand::constant(index)]);
        [0, 1].map(load).into()
    }

    fn word_address(ctx: &mut EmitterContext, lo: Operand, word: i32) -> Operand {
        if word == 0 {
            lo
        } else {
            ctx.i_add(lo, Operand::constant(word * 4))
        }
    }

    /// Emits the loads of some words of an access at `(lo, hi)` and returns the results.
    fn load_words(
        ctx: &mut EmitterContext,
        kind: StorageKind,
        (lo, hi): (Operand, Operand),
        words: &[i32],
    ) -> Vec<Operand> {
        let load = |&word: &i32| {
            let address = (word_address(ctx, lo, word), hi);
            load_word(ctx, kind, address, word)
        };
        words.iter().map(load).collect()
    }

    /// Emits the load of word `word` of an access. The word itself is at `(lo, hi)`.
    fn load_word(
        ctx: &mut EmitterContext,
        kind: StorageKind,
        (lo, hi): (Operand, Operand),
        word: i32,
    ) -> Operand {
        let dest = emitter_context::local();
        let mut op = Operation::with_storage(Instruction::LOAD, kind, Some(dest), vec![lo, hi]);
        op.index = if is_wide_global_memory(kind) { word } else { 0 };
        ctx.add_operation(op);
        dest
    }

    /// Emits the stores of some words of an access at `(lo, hi)` and returns the values.
    fn store_words(
        ctx: &mut EmitterContext,
        kind: StorageKind,
        (lo, hi): (Operand, Operand),
        words: &[i32],
    ) -> Vec<Operand> {
        let store = |&word: &i32| {
            let value = ctx.i_multiply(lo, Operand::constant(word + 2));
            let sources = vec![word_address(ctx, lo, word), hi, value];
            let mut op = Operation::with_storage(Instruction::STORE, kind, None, sources);
            op.index = if is_wide_global_memory(kind) { word } else { 0 };
            ctx.add_operation(op);
            value
        };
        words.iter().map(store).collect()
    }

    #[test]
    fn words_of_aligned_accesses_share_a_bda_call() {
        for (kind, words, load, store) in [
            (
                StorageKind::GlobalMemory64,
                &[0, 1][..],
                "BdaGlobalLoad64",
                "BdaGlobalStore64",
            ),
            (
                StorageKind::GlobalMemory128,
                &[0, 1, 2, 3],
                "BdaGlobalLoad128",
                "BdaGlobalStore128",
            ),
        ] {
            let mut ctx = EmitterContext::new();
            let (lo, hi) = unknown_address(&mut ctx);
            let loaded = load_words(&mut ctx, kind, (lo, hi), words);
            let stored = store_words(&mut ctx, kind, (lo, hi), words);
            let result = lower(ctx, true);

            let store_args = [vec![lo, hi], stored].concat();
            assert_eq!(
                result.calls,
                [
                    (load.to_owned(), vec![lo, hi], loaded),
                    (store.to_owned(), store_args, vec![])
                ]
            );
        }
    }

    #[test]
    fn unused_words_shrink_bda_loads() {
        let kind = StorageKind::GlobalMemory128;
        // The words that are used, the function, and the first word that it loads.
        for (words, name, first_word) in [
            (&[0, 1][..], "BdaGlobalLoad64", 0),
            (&[2, 3], "BdaGlobalLoad64", 2),
            (&[1, 2], "BdaGlobalLoad128", 0),
            (&[1, 3], "BdaGlobalLoad128", 0),
            (&[0, 3], "BdaGlobalLoad128", 0),
            (&[0, 1, 3], "BdaGlobalLoad128", 0),
            (&[1, 2, 3], "BdaGlobalLoad128", 0),
            (&[2], "BdaGlobalLoad32", 2),
        ] {
            for offset in [0, 0x20, -0x20, -4] {
                let mut ctx = EmitterContext::new();
                let (lo, hi) = unknown_address(&mut ctx);
                let loaded: Vec<_> = words
                    .iter()
                    .map(|&word| {
                        let word_lo = ctx.i_add(lo, Operand::constant(offset + word * 4));
                        load_word(&mut ctx, kind, (word_lo, hi), word)
                    })
                    .collect();
                let result = lower(ctx, true);

                assert_eq!(result.called_names(), [name], "{words:?}");
                let (_, args, dests) = &result.calls[0];
                let address = result.split_address(args[0]);
                assert_eq!(address, (lo, offset + first_word * 4), "{words:?}");
                assert_eq!(args[1], hi);
                for (&dest, word) in dests.iter().zip(first_word..) {
                    let position = words.iter().position(|&used| used == word);
                    let expected = position.map_or_else(Operand::undefined, |i| loaded[i]);
                    assert_eq!(dest, expected, "{words:?}");
                }
            }
        }
    }

    #[test]
    fn incomplete_stores_leave_the_other_words_alone() {
        let mut ctx = EmitterContext::new();
        let address = unknown_address(&mut ctx);
        store_words(&mut ctx, StorageKind::GlobalMemory128, address, &[0, 1, 3]);
        assert_eq!(lower(ctx, true).called_names(), ["BdaGlobalStore32"; 3]);
    }

    #[test]
    fn accesses_without_alignment_are_not_combined() {
        let kind = StorageKind::GlobalMemory;
        let mut ctx = EmitterContext::new();
        let address = unknown_address(&mut ctx);
        load_words(&mut ctx, kind, address, &[0, 1, 2, 3]);
        store_words(&mut ctx, kind, address, &[0, 1]);
        assert_eq!(
            lower(ctx, true).called_names(),
            [["BdaGlobalLoad32"; 4].as_slice(), &["BdaGlobalStore32"; 2]].concat()
        );
    }

    #[test]
    fn memory_operations_between_words_keep_them_separate() {
        type Emit = fn(&mut EmitterContext, (Operand, Operand));
        let store: Emit = |ctx, address| {
            store_words(ctx, StorageKind::GlobalMemory, address, &[0]);
        };
        let barrier: Emit = |ctx, _| {
            ctx.memory_barrier();
        };
        let arithmetic: Emit = |ctx, (lo, hi)| {
            ctx.i_add(lo, hi);
        };
        let kind = StorageKind::GlobalMemory64;
        for (emit, is_combined) in [(store, false), (barrier, false), (arithmetic, true)] {
            for access in [load_words, store_words] {
                let mut ctx = EmitterContext::new();
                let address = unknown_address(&mut ctx);
                access(&mut ctx, kind, address, &[0]);
                emit(&mut ctx, address);
                access(&mut ctx, kind, address, &[1]);
                let result = lower(ctx, true);
                let names = result.called_names();
                let has_wide_call = names.iter().any(|name| name.ends_with("64"));
                assert_eq!(has_wide_call, is_combined, "{names:?}");
            }
        }
    }

    #[test]
    fn words_of_different_accesses_are_not_combined() {
        let kind = StorageKind::GlobalMemory64;
        let mut ctx = EmitterContext::new();
        let (lo, hi) = unknown_address(&mut ctx);
        let (other_lo, other_hi) = unknown_address(&mut ctx);
        // Another base, another high half, and another distance.
        for address in [(other_lo, hi), (lo, other_hi)] {
            load_words(&mut ctx, kind, (lo, hi), &[0]);
            load_words(&mut ctx, kind, address, &[1]);
        }
        let next = ctx.i_add(lo, Operand::constant(8));
        load_words(&mut ctx, kind, (lo, hi), &[0]);
        load_words(&mut ctx, kind, (next, hi), &[1]);
        assert_eq!(lower(ctx, true).called_names(), ["BdaGlobalLoad32"; 6]);

        // Complete accesses in a row are told apart.
        let mut ctx = EmitterContext::new();
        let address = unknown_address(&mut ctx);
        load_words(&mut ctx, kind, address, &[0, 1]);
        load_words(&mut ctx, kind, address, &[0, 1]);
        load_words(
            &mut ctx,
            StorageKind::GlobalMemory128,
            address,
            &[0, 1, 2, 3],
        );
        assert_eq!(
            lower(ctx, true).called_names(),
            ["BdaGlobalLoad64", "BdaGlobalLoad64", "BdaGlobalLoad128"]
        );
    }

    #[test]
    fn known_storage_buffers_are_preferred_over_bda() {
        let words = &[0, 1, 2, 3];
        let lower_known = |kind| {
            let mut ctx = EmitterContext::new();
            let base = [0x58, 0x59].map(|offset| Operand::from_cbuf(0, offset));
            let (offset, _) = unknown_address(&mut ctx);
            let lo = ctx.i_add(base[0], offset);
            load_words(&mut ctx, kind, (lo, base[1]), words);
            store_words(&mut ctx, kind, (lo, base[1]), words);
            lower(ctx, true)
        };
        let expected = lower_known(StorageKind::GlobalMemory);
        let result = lower_known(StorageKind::GlobalMemory128);
        assert_eq!(result.kinds(), expected.kinds());
        assert_eq!(result.calls, []);
        assert_eq!(result.storage_buffers, 1);
        for inst in [Instruction::LOAD, Instruction::STORE] {
            let kinds = result.kinds();
            let accesses = kinds
                .iter()
                .filter(|&&kind| kind == (inst, StorageKind::StorageBuffer));
            assert_eq!(accesses.count(), words.len());
        }
    }

    #[test]
    fn words_of_texture_handles_are_loaded_one_by_one() {
        // The passes for bindless textures only find the first result of a call.
        for (handle_word, expected) in [
            (0, &["BdaGlobalLoad64"][..]),
            (1, &["BdaGlobalLoad32", "BdaGlobalLoad32"]),
        ] {
            let mut ctx = EmitterContext::new();
            let address = unknown_address(&mut ctx);
            let kind = StorageKind::GlobalMemory64;
            let loaded = load_words(&mut ctx, kind, address, &[0, 1]);
            let handle = ctx.bitwise_and(loaded[handle_word], Operand::constant(0xF_FFFF));
            let coordinate = Operand::constant(0);
            ctx.texture_sample(
                SamplerType::TEXTURE_2D,
                TextureFlags::BINDLESS,
                SetBindingPair::new(0, 0),
                1,
                &[emitter_context::local()],
                &[handle, coordinate, coordinate],
            );
            assert_eq!(lower(ctx, true).called_names(), expected);
        }
    }

    #[test]
    fn aligned_accesses_are_lowered_without_bda() {
        let lower_unknown = |kind| {
            let mut ctx = EmitterContext::new();
            let address = unknown_address(&mut ctx);
            load_words(&mut ctx, kind, address, &[0, 1]);
            store_words(&mut ctx, kind, address, &[0, 1]);
            lower(ctx, false).kinds()
        };
        assert_eq!(
            lower_unknown(StorageKind::GlobalMemory64),
            lower_unknown(StorageKind::GlobalMemory)
        );
    }

    /// Number of storage buffers that a shader can use.
    const STORAGE_BUFFER_SLOTS: i32 = 16;

    /// Runs the pass on blocks of Maxwell code, after `used_slots` storage buffers were
    /// reserved by other code. Returns all generated functions.
    fn lower_blocks(
        blocks: &mut [BasicBlock],
        supports_bda: bool,
        used_slots: i32,
    ) -> Vec<IrFunction> {
        let stage = ShaderStage::Compute;
        let gpu_accessor = Arc::new(TestGpuAccessor { supports_bda });
        let mut manager = ResourceManager::new(stage, gpu_accessor.clone(), None);
        for slot in 0..used_slots {
            let binding = manager.try_get_storage_buffer_binding(1, slot * 4, false);
            assert!(binding.is_some());
        }
        let mut hfm = HelperFunctionManager::new(Vec::new(), stage);
        run_pass(
            &mut hfm,
            blocks,
            &mut manager,
            gpu_accessor.as_ref(),
            TargetLanguage::Spirv,
            false,
        );
        hfm.into_function_list()
    }

    /// Creates blocks that start with one operation on global memory. Its address is a
    /// phi of the storage buffers at the given offsets of constant buffer 0.
    fn multi_target_blocks(
        inst: Instruction,
        dest: Option<Operand>,
        values: &[Operand],
        base_offsets: [i32; 2],
    ) -> Vec<BasicBlock> {
        let mut blocks: Vec<_> = (0..3).map(BasicBlock::with_index).collect();
        let address = [0, 1].map(|half| {
            let dest = emitter_context::local();
            let mut phi = PhiNode::new(dest);
            for (pred, base) in base_offsets.iter().enumerate() {
                phi.add_source(pred + 1, Operand::from_cbuf(0, base + half));
            }
            blocks[0].append(IrNode::Phi(phi));
            dest
        });
        blocks[0].append(IrNode::Op(Operation::with_storage(
            inst,
            StorageKind::GlobalMemory,
            dest,
            [address.as_slice(), values].concat(),
        )));
        blocks
    }

    fn find_operations(blocks: &[BasicBlock], inst: Instruction) -> Vec<&Operation> {
        let nodes = blocks.iter().flat_map(|block| &block.operations);
        let operations = nodes.filter_map(IrNode::as_operation);
        operations.filter(|op| op.inst == inst).collect()
    }

    #[test]
    fn multi_target_compare_and_swap_compares_before_swapping() {
        let inst = Instruction::ATOMIC_COMPARE_AND_SWAP;
        let (compare, new) = (Operand::constant(7), Operand::constant(9));
        let dest = Some(emitter_context::local());
        let mut blocks = multi_target_blocks(inst, dest, &[compare, new], [0x58, 0x60]);
        let functions = lower_blocks(&mut blocks, false, 0);

        let calls = find_operations(&blocks, Instruction::CALL);
        assert_eq!(calls[0].sources[3..], [compare, new]);
        assert_eq!(functions.len(), 1);
        let swaps = find_operations(&functions[0].blocks, inst);
        assert_eq!(swaps.len(), 2);
        for swap in swaps {
            assert_eq!(swap.storage_kind, StorageKind::StorageBuffer);
            // The function takes the address, followed by the operands of the call.
            let args = [2, 3].map(emitter_context::argument);
            assert_eq!(swap.sources[3..], args);
        }
    }

    #[test]
    fn spilled_pointers_with_several_offsets_are_resolved() {
        let base = [0x58, 0x59].map(|offset| Operand::from_cbuf(0, offset));
        let (memory, slot) = (Operand::constant(0), Operand::constant(4));
        let load = |ctx: &mut EmitterContext, kind, address: [Operand; 2]| {
            let dest = emitter_context::local();
            ctx.add_with_storage(Instruction::LOAD, kind, Some(dest), &address);
            dest
        };
        let store = |ctx: &mut EmitterContext, value| {
            ctx.add_with_storage(
                Instruction::STORE,
                StorageKind::LocalMemory,
                None,
                &[memory, slot, value],
            );
        };

        let mut ctx = EmitterContext::new();
        store(&mut ctx, base[0]);
        for _ in 0..2 {
            let pointer = load(&mut ctx, StorageKind::LocalMemory, [memory, slot]);
            let next = ctx.i_add(pointer, Operand::constant(16));
            store(&mut ctx, next);
        }
        let pointer = load(&mut ctx, StorageKind::LocalMemory, [memory, slot]);
        let address = ctx.i_add(pointer, Operand::constant(8));
        let dest = load(&mut ctx, StorageKind::GlobalMemory, [address, base[1]]);
        let mut blocks = vec![BasicBlock::with_index(0)];
        blocks[0].operations = ctx.get_operations();
        assert_eq!(lower_blocks(&mut blocks, false, 0).len(), 0);

        // The constant is part of the address, and must not be added once more.
        let offsets = find_operations(&blocks, Instruction::SUBTRACT);
        assert_eq!(offsets.len(), 1);
        assert_eq!(offsets[0].sources, [address, base[0]]);
        let shifts = find_operations(&blocks, Instruction::SHIFT_RIGHT_U32);
        assert_eq!(*shifts[0].source(0), offsets[0].dests[0]);
        let loads = find_operations(&blocks, Instruction::LOAD);
        let load = loads.last().unwrap();
        assert_eq!(load.storage_kind, StorageKind::StorageBuffer);
        assert_eq!(load.dests, [dest]);
        assert_eq!(*load.source(2), shifts[0].dests[0]);
    }

    #[test]
    fn multi_target_accesses_without_free_slots_use_bda() {
        for free_slots in 0..=2 {
            for (inst, name) in [
                (Instruction::LOAD, "BdaGlobalLoad32"),
                (Instruction::STORE, "BdaGlobalStore32"),
            ] {
                let mut blocks = if inst == Instruction::LOAD {
                    multi_target_blocks(inst, Some(emitter_context::local()), &[], [0x58, 0x60])
                } else {
                    multi_target_blocks(inst, None, &[Operand::constant(9)], [0x58, 0x60])
                };
                let functions = lower_blocks(&mut blocks, true, STORAGE_BUFFER_SLOTS - free_slots);

                let called_function = |blocks: &[BasicBlock]| {
                    let calls = find_operations(blocks, Instruction::CALL);
                    let call = calls.first()?;
                    Some(&functions[call.source(0).value as usize])
                };
                let helper = called_function(&blocks).expect("the access must not be dropped");
                if free_slots == 0 {
                    assert_eq!(helper.name, name);
                    continue;
                }
                // The targets without a storage buffer are left to the fallback.
                let has_fallback = free_slots == 1;
                let accesses = find_operations(&helper.blocks, inst);
                assert_eq!(accesses.len(), free_slots as usize);
                let fallback =
                    called_function(&helper.blocks).map(|function| function.name.as_str());
                assert_eq!(fallback, has_fallback.then_some(name));
                assert_eq!(helper.name.ends_with("_BdaFallback"), has_fallback);
            }
        }
    }

    #[test]
    fn multi_target_accesses_without_bda_keep_the_reserved_targets() {
        let dest = Some(emitter_context::local());
        let mut blocks = multi_target_blocks(Instruction::LOAD, dest, &[], [0x58, 0x60]);
        let functions = lower_blocks(&mut blocks, false, STORAGE_BUFFER_SLOTS - 1);
        assert_eq!(functions.len(), 1);
        let loads = find_operations(&functions[0].blocks, Instruction::LOAD);
        assert_eq!(loads.len(), 1);
    }
}
