// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Global-to-storage pass.
//!
//! Rewrites global memory operations to use storage buffer accesses.
//! When a global address can be traced back to a known constant-buffer
//! base/size pair, the pass either inlines a storage-buffer operation or
//! generates a helper function call.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

use crate::gpu_accessor::GpuAccessor;
use crate::ir::{
    BasicBlock, Instruction, IrFunction, IrNode, Operand, OperandType, Operation, PhiNode,
    StorageKind,
};
use crate::translation::control_flow_graph::ControlFlowGraph;
use crate::translation::emitter_context::{self, EmitterContext};
use crate::translation::helper_function_manager::HelperFunctionManager;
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

struct GtsContext {
    entries: Vec<Entry>,
    shared_entries: HashMap<LsKey, HashMap<u32, SearchResult>>,
    bda_entries: HashMap<(Instruction, StorageKind, bool), usize>,
}

impl GtsContext {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            shared_entries: HashMap::new(),
            bda_entries: HashMap::new(),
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
#[allow(clippy::too_many_lines)]
pub fn run_pass(
    hfm: &mut HelperFunctionManager,
    blocks: &mut [BasicBlock],
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    target_language: TargetLanguage,
    is_ampere: bool,
) {
    let mut gts_ctx = GtsContext::new();
    let def_map = DefMap::build(blocks);

    for blk_index in 0..blocks.len() {
        let mut i = 0;
        while i < blocks[blk_index].operations.len() {
            let Some(op) = blocks[blk_index].operations[i].as_operation() else {
                i += 1;
                continue;
            };

            if is_global_memory(op.storage_kind) {
                let inst = op.inst;
                let has_dest = op.dest().is_some();
                let result = replace_global_with_storage(
                    &mut gts_ctx,
                    &def_map,
                    hfm,
                    resource_manager,
                    gpu_accessor,
                    target_language,
                    is_ampere,
                    blocks,
                    blk_index,
                    i,
                );

                match result {
                    ReplaceResult::Replaced(new_idx) => {
                        // Resume AFTER the returned node: the C# `RunPass` does
                        // `node = nextNode` and the loop then advances to
                        // `node.Next`. Re-examining the returned node would
                        // re-process a `turn_into_copy` result, whose stale
                        // global-memory storage kind still matches the filter.
                        i = new_idx + 1;
                        continue;
                    }
                    ReplaceResult::Failed(op_idx) => {
                        // `op_idx` is where the global memory op now lives
                        // (offset-computation ops may have been inserted before
                        // it); the C# original addresses the operation object
                        // directly, so it needs no such adjustment.
                        gpu_accessor.log(&format!(
                            "Failed to reserve storage buffer for global memory operation \"{inst:?}\"."
                        ));
                        if has_dest {
                            blocks[blk_index].operations[op_idx]
                                .as_operation_mut()
                                .unwrap()
                                .turn_into_copy(Operand::constant(0));
                            i = op_idx;
                        } else {
                            blocks[blk_index].operations.remove(op_idx);
                            i = op_idx;
                            continue;
                        }
                    }
                }
            } else {
                let op = blocks[blk_index].operations[i].as_operation().unwrap();
                if op.inst == Instruction::STORE
                    && (op.storage_kind == StorageKind::SharedMemory
                        || op.storage_kind == StorageKind::LocalMemory)
                {
                    if let Some((mem_type, base_offset, const_off)) =
                        try_get_memory_offsets(&def_map, op)
                    {
                        let value = *op.source(op.sources_count() - 1);
                        let result = find_unique_base_address_cb(
                            &gts_ctx, &def_map, blocks, blk_index, value, false,
                        );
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

            i += 1;
        }
    }
}

enum ReplaceResult {
    /// Replaced; the index to resume scanning from.
    Replaced(usize),
    /// Replacement failed; the untouched global-memory operation now lives at
    /// this index (offset-computation ops may have been inserted before it).
    Failed(usize),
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
    )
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

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn replace_global_with_storage(
    gts_ctx: &mut GtsContext,
    def_map: &DefMap,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    target_language: TargetLanguage,
    is_ampere: bool,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    op_index: usize,
) -> ReplaceResult {
    let op = blocks[blk_index].operations[op_index]
        .as_operation()
        .unwrap();
    let global_address = *op.source(0);
    let global_address_high = (op.sources_count() > 1).then(|| *op.source(1));

    let mut result =
        find_unique_base_address_cb(gts_ctx, def_map, blocks, blk_index, global_address, true);
    if let Some(hi) = global_address_high.filter(|_| is_ampere) {
        // On Ampere, implicit-GEMM / DLSS conv kernels initialize a pointer from
        // a 64-bit CB base (`c0[0x58] + tile_off`) and then step it inside a loop
        // by adding 64-bit CB stride deltas (`ptr = phi + c0[0x84]`, `c0[0x86]`,
        // ..., `c0[0x92]`). Shallow `ADD` matching falsely latches onto the delta
        // word (`va = 0x80` -> unmapped -> zeros) or onto a 32-bit scalar uniform
        // offset (`cb1[0]` = 0x8/0x10/0x130) added to a dynamic 64-bit pointer.
        // Trace to the root 64-bit CB base and reject any low-only CB match whose
        // upper half `(slot, off + 1)` is absent from `global_address_high`.
        match find_root_base_address_cb_ampere(
            gts_ctx,
            def_map,
            blocks,
            blk_index,
            global_address,
            hi,
        ) {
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
                        def_map,
                        blocks,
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
                        def_map,
                        blocks,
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
            def_map,
            blocks,
            blk_index,
            global_address,
            global_address_high,
        );
    }

    if result.found() {
        let (offset, inserted) = compute_offset(
            blocks,
            blk_index,
            op_index,
            global_address,
            gpu_accessor,
            &result,
        );
        // `compute_offset` inserts its offset-computation ops before the
        // global memory op, shifting it (the C# original works on a linked
        // list, where `node` stays stable across `AddBefore`).
        let op_index = op_index + inserted;

        let op = blocks[blk_index].operations[op_index]
            .as_operation()
            .unwrap();
        let single_res = if can_use_inline_storage_op(op, target_language) {
            generate_inline_storage_op(
                resource_manager,
                blocks,
                blk_index,
                op_index,
                offset,
                &result,
            )
        } else if let Some(function_id) = try_generate_single_target_storage_op(
            gts_ctx,
            hfm,
            resource_manager,
            target_language,
            op,
            &result,
        ) {
            generate_call_storage_op(blocks, blk_index, op_index, Some(offset), function_id)
        } else {
            ReplaceResult::Failed(op_index)
        };
        if let ReplaceResult::Replaced(_) = single_res {
            return single_res;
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
            let op = blocks[blk_index].operations[op_index]
                .as_operation()
                .unwrap();
            if let Some(function_id) =
                try_generate_bda_global_op(gts_ctx, hfm, resource_manager, op)
            {
                return generate_call_storage_op(blocks, blk_index, op_index, None, function_id);
            }
        }
        ReplaceResult::Failed(op_index)
    } else {
        let op = blocks[blk_index].operations[op_index]
            .as_operation()
            .unwrap();
        try_generate_multi_target_storage_op(
            gts_ctx,
            def_map,
            hfm,
            resource_manager,
            gpu_accessor,
            target_language,
            is_ampere,
            blocks,
            blk_index,
            op,
        )
        .map_or(ReplaceResult::Failed(op_index), |function_id| {
            generate_call_storage_op(blocks, blk_index, op_index, None, function_id)
        })
    }
}

/// Computes the storage buffer offset from the global address.
///
/// Returns the offset operand plus the number of operations inserted before
/// `op_index` (the caller must shift its index by that amount -- the C#
/// original works on a linked list where the current node stays stable).
#[allow(clippy::too_many_arguments)]
fn compute_offset(
    blocks: &mut [BasicBlock],
    blk_index: usize,
    op_index: usize,
    global_address: Operand,
    gpu_accessor: &dyn GpuAccessor,
    result: &SearchResult,
) -> (Operand, usize) {
    let storage_unaligned = gpu_accessor.query_has_unaligned_storage_buffer();

    if storage_unaligned {
        let base_address = emitter_context::cbuf(result.sb_cb_slot, result.sb_cb_offset);
        let alignment = gpu_accessor.query_host_storage_buffer_offset_alignment();
        let base_address_masked = emitter_context::local();
        let host_offset = emitter_context::local();

        let mask_op = IrNode::Op(Operation::new(
            Instruction::BITWISE_AND,
            0,
            vec![base_address_masked],
            vec![base_address, Operand::constant(-alignment)],
        ));
        let sub_op = IrNode::Op(Operation::new(
            Instruction::SUBTRACT,
            0,
            vec![host_offset],
            vec![global_address, base_address_masked],
        ));

        blocks[blk_index].operations.insert(op_index, sub_op);
        blocks[blk_index].operations.insert(op_index, mask_op);
        (host_offset, 2)
    } else if let Some(base_offset) = result.offset {
        if result.const_offset != 0 {
            let new_offset = emitter_context::local();
            let add_op = IrNode::Op(Operation::new(
                Instruction::ADD,
                0,
                vec![new_offset],
                vec![base_offset, Operand::constant(result.const_offset)],
            ));
            blocks[blk_index].operations.insert(op_index, add_op);
            (new_offset, 1)
        } else {
            (base_offset, 0)
        }
    } else {
        let base_address = emitter_context::cbuf(result.sb_cb_slot, result.sb_cb_offset);
        let host_offset = emitter_context::local();
        let sub_op = IrNode::Op(Operation::new(
            Instruction::SUBTRACT,
            0,
            vec![host_offset],
            vec![global_address, base_address],
        ));
        blocks[blk_index].operations.insert(op_index, sub_op);
        (host_offset, 1)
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

fn generate_inline_storage_op(
    resource_manager: &mut ResourceManager,
    blocks: &mut [BasicBlock],
    blk_index: usize,
    op_index: usize,
    offset: Operand,
    result: &SearchResult,
) -> ReplaceResult {
    let op = blocks[blk_index].operations[op_index]
        .as_operation()
        .unwrap();
    let is_store = op.inst == Instruction::STORE || op.inst.is_atomic();

    let Some(binding) = resource_manager.try_get_storage_buffer_binding(
        result.sb_cb_slot,
        result.sb_cb_offset,
        is_store,
    ) else {
        return ReplaceResult::Failed(op_index);
    };

    let word_offset = emitter_context::local();
    let op = blocks[blk_index].operations[op_index]
        .as_operation()
        .unwrap();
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

    let shift_op = IrNode::Op(Operation::new(
        Instruction::SHIFT_RIGHT_U32,
        0,
        vec![word_offset],
        vec![offset, Operand::constant(2)],
    ));

    let storage_op = IrNode::Op(Operation::with_storage(
        inst,
        StorageKind::StorageBuffer,
        dest,
        sources,
    ));

    let block = &mut blocks[blk_index];
    block.operations.insert(op_index, storage_op);
    block.operations.insert(op_index, shift_op);

    // Remove the original operation (now shifted to op_index + 2).
    block.operations.remove(op_index + 2);

    // Return index of the new storage op.
    ReplaceResult::Replaced(op_index + 1)
}

// ---------------------------------------------------------------------------
// generate_call_storage_op
// ---------------------------------------------------------------------------

fn generate_call_storage_op(
    blocks: &mut [BasicBlock],
    blk_index: usize,
    op_index: usize,
    offset: Option<Operand>,
    function_id: usize,
) -> ReplaceResult {
    let op = blocks[blk_index].operations[op_index]
        .as_operation()
        .unwrap();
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

    let ret_val = if returns_value {
        Some(emitter_context::local())
    } else {
        None
    };

    let call_op = IrNode::Op(Operation::new(
        Instruction::CALL,
        0,
        ret_val.map_or_else(Vec::new, |v| vec![v]),
        sources,
    ));

    let block = &mut blocks[blk_index];
    block.operations.insert(op_index, call_op);

    if returns_value {
        // Original op is now at op_index + 1; turn it into a copy.
        block.operations[op_index + 1]
            .as_operation_mut()
            .unwrap()
            .turn_into_copy(ret_val.unwrap());
        ReplaceResult::Replaced(op_index + 1)
    } else {
        // Remove the original.
        block.operations.remove(op_index + 1);
        ReplaceResult::Replaced(op_index)
    }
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

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn try_generate_multi_target_storage_op(
    gts_ctx: &mut GtsContext,
    def_map: &DefMap,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    gpu_accessor: &dyn GpuAccessor,
    target_language: TargetLanguage,
    is_ampere: bool,
    blocks: &[BasicBlock],
    blk_index: usize,
    operation: &Operation,
) -> Option<usize> {
    let can_bda = target_language == TargetLanguage::Spirv
        && gpu_accessor.query_host_supports_buffer_device_address();
    // Phi worklist entries are phi destination ids: SSA gives each phi a
    // unique destination, standing in for the C# `PhiNode` object identity.
    let mut phis: VecDeque<&PhiNode> = VecDeque::new();
    let mut visited: HashSet<i32> = HashSet::new();
    let mut target_cbs: Vec<u32> = Vec::new();
    let mut has_untraced_phi = false;

    let mut global_address = *operation.source(0);

    // Strip a constant add to find the base address for phi resolution.
    if let Some(add_op) = def_map.operation(global_address) {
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

    if let Some(phi) = def_map.phi(global_address) {
        if visited.insert(phi.dest.map_or(i32::MIN, |d| d.value)) {
            phis.push_back(phi);
        }
    } else {
        let result = find_unique_base_address_cb(
            gts_ctx,
            def_map,
            blocks,
            blk_index,
            *operation.source(0),
            false,
        );
        if result.found() {
            let hi_ok = !is_ampere
                || operation.sources_count() <= 1
                || ampere_hi_contains_cb_pair(
                    def_map,
                    blocks,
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

            let mut result = find_unique_base_address_cb(
                gts_ctx,
                def_map,
                blocks,
                phi_block_idx,
                phi_source,
                false,
            );
            if !result.found() {
                result = find_unique_base_address_cb_deep(
                    gts_ctx,
                    def_map,
                    blocks,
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
            } else if let Some(inner) = def_map.phi(phi_source) {
                if visited.insert(inner.dest.map_or(i32::MIN, |d| d.value)) {
                    phis.push_back(inner);
                }
            } else {
                has_untraced_phi = true;
            }
        }
    }

    target_cbs.sort_unstable();

    if target_cbs.is_empty() {
        if can_bda {
            if let Some(fid) = try_generate_bda_global_op(gts_ctx, hfm, resource_manager, operation)
            {
                return Some(fid);
            }
        }
        if std::env::var_os("RYUJINX_GTS_TRACE").is_some() {
            static CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 30 {
                fn fmt_tree(def_map: &DefMap, opnd: Operand, depth: usize) -> String {
                    if depth == 0 {
                        return format!("{:?}({})", opnd.op_type, opnd.value);
                    }
                    match opnd.op_type {
                        OperandType::Constant => format!("const({:#x})", opnd.value),
                        OperandType::ConstantBuffer => {
                            format!("cb[{}][{:#x}]", opnd.cbuf_slot(), opnd.cbuf_offset() * 4)
                        }
                        OperandType::LocalVariable => def_map.operation(opnd).map_or_else(
                            || {
                                def_map.phi(opnd).map_or_else(
                                    || format!("L{}", opnd.value),
                                    |phi| {
                                        let srcs: Vec<String> = (0..phi.sources_count().min(3))
                                            .map(|i| fmt_tree(def_map, *phi.source(i), depth - 1))
                                            .collect();
                                        format!("PHI({})", srcs.join(", "))
                                    },
                                )
                            },
                            |op| {
                                let srcs: Vec<String> = (0..op.sources_count())
                                    .map(|i| fmt_tree(def_map, *op.source(i), depth - 1))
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
                    fmt_tree(def_map, *operation.source(0), 5),
                    fmt_tree(def_map, *operation.source(1), 4),
                );
            }
        }
        gpu_accessor.log(&format!(
            "Failed to find storage buffer for global memory operation \"{:?}\".",
            operation.inst
        ));
    }

    let bda_fallback_fid = if has_untraced_phi && can_bda {
        try_generate_bda_global_op(gts_ctx, hfm, resource_manager, operation)
    } else {
        None
    };
    let has_bda_fallback = bda_fallback_fid.is_some();

    if let Some(fid) = gts_ctx.try_get_function_id(operation, true, has_bda_fallback, &target_cbs) {
        return Some(fid);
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

        // If generation failed, skip this target.
        {
            let result_val_opt = result_value?;
            if let Some(rv) = result_val_opt {
                ctx.return_val(rv);
            } else {
                ctx.return_void();
            }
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
    Some(fid)
}

/// Registers (or reuses) a named `BdaGlobal*` helper function that the SPIR-V
/// backend lowers directly to a 2-level `PhysicalStorageBuffer64` page-table
/// lookup + load/store/atomic using `support_buffer.bda_page_table_addr`.
fn try_generate_bda_global_op(
    gts_ctx: &mut GtsContext,
    hfm: &mut HelperFunctionManager,
    resource_manager: &mut ResourceManager,
    operation: &Operation,
) -> Option<usize> {
    let is_const_load = operation.inst == Instruction::LOAD
        && operation.storage_kind == StorageKind::GlobalMemory
        && operation.index == 1;
    let is_write = operation.inst == Instruction::STORE || operation.inst.is_atomic();
    let key = (operation.inst, operation.storage_kind, is_const_load);
    if let Some(&fid) = gts_ctx.bda_entries.get(&key) {
        resource_manager.uses_global_bda = true;
        if is_write {
            resource_manager.uses_global_bda_write = true;
        }
        return Some(fid);
    }

    let name = match operation.inst {
        Instruction::LOAD => match operation.storage_kind {
            StorageKind::GlobalMemory if is_const_load => "BdaGlobalConstLoad32",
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

    let in_arguments_count = if operation.inst == Instruction::ATOMIC_COMPARE_AND_SWAP {
        4
    } else if operation.inst == Instruction::STORE || operation.inst.is_atomic() {
        3
    } else {
        2
    };
    let returns_value = operation.dest().is_some();

    let mut ctx = EmitterContext::new();
    // Touch all input arguments in a benign stub so structured-IR type inference
    // assigns concrete 32-bit integer types to every parameter; SPIR-V codegen
    // replaces the entire body of `BdaGlobal*` functions with native BDA IR.
    let mut acc = emitter_context::argument(0);
    for a in 1..in_arguments_count {
        acc = ctx.bitwise_or(acc, emitter_context::argument(a));
    }
    if returns_value {
        ctx.return_val(acc);
    } else {
        let _ = acc;
        ctx.return_void();
    }

    let cfg = ControlFlowGraph::create(ctx.get_operations());
    let function = IrFunction::new(
        cfg.blocks,
        name.to_owned(),
        returns_value,
        in_arguments_count,
        0,
    );
    let fid = hfm.add_function(function);
    gts_ctx.bda_entries.insert(key, fid);
    resource_manager.uses_global_bda = true;
    if is_write {
        resource_manager.uses_global_bda_write = true;
    }
    Some(fid)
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
                &[binding_op, e0, word_offset, value, cmp],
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
    let lbl_loop_head = emitter_context::label();
    ctx.mark_label(lbl_loop_head);

    let old_value = ctx.load_binding_2(
        StorageKind::StorageBuffer,
        binding,
        emitter_context::const_val(0),
        word_offset,
    );

    let new_value = op_callback(ctx, old_value);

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
                old_value,
                new_value,
            ],
        );
        d
    };

    let cas_fail = ctx.i_compare_not_equal(cas_result, old_value);
    ctx.branch_if_true(lbl_loop_head, cas_fail);

    old_value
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
    def_map: &DefMap,
    blocks: &[BasicBlock],
    blk_index: usize,
    global_address: Operand,
    needs_offset: bool,
) -> SearchResult {
    let global_address =
        utils::find_last_operation(global_address, blocks, blk_index, def_map.phi_nodes(), true);

    if global_address.op_type == OperandType::ConstantBuffer {
        return get_base_address_cb_with_offset(global_address, Operand::constant(0), 0);
    }

    let mut operation = def_map.operation(global_address);

    if operation.is_none_or(|op| op.inst != Instruction::ADD) {
        return find_base_address_cb_from_memory(gts_ctx, def_map, operation, 0, needs_offset);
    }

    let op = operation.unwrap();
    let src1 = *op.source(0);
    let src2 = *op.source(1);

    let mut const_offset = 0i32;

    if (src1.op_type == OperandType::LocalVariable && src2.op_type == OperandType::Constant)
        || (src2.op_type == OperandType::LocalVariable && src1.op_type == OperandType::Constant)
    {
        let (base_addr, offset_val) = if src1.op_type == OperandType::LocalVariable {
            (
                utils::find_last_operation(src1, blocks, blk_index, def_map.phi_nodes(), true),
                src2,
            )
        } else {
            (
                utils::find_last_operation(src2, blocks, blk_index, def_map.phi_nodes(), true),
                src1,
            )
        };

        let result = get_base_address_cb_with_offset(base_addr, offset_val, 0);
        if result.found() {
            return result;
        }

        const_offset = offset_val.value;
        operation = def_map.operation(base_addr);

        if operation.is_none_or(|op| op.inst != Instruction::ADD) {
            return find_base_address_cb_from_memory(
                gts_ctx,
                def_map,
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

fn collect_ampere_hi_cbs(
    def_map: &DefMap,
    blocks: &[BasicBlock],
    blk_index: usize,
    opnd: Operand,
    depth: usize,
    visited: &mut HashSet<i32>,
    out: &mut Vec<(i32, i32)>,
) {
    if depth == 0 {
        return;
    }
    let opnd = utils::find_last_operation(opnd, blocks, blk_index, def_map.phi_nodes(), true);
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
    if let Some(op) = def_map.operation(opnd) {
        match op.inst {
            Instruction::ADD | Instruction::BITWISE_OR => {
                collect_ampere_hi_cbs(
                    def_map,
                    blocks,
                    blk_index,
                    *op.source(0),
                    depth - 1,
                    visited,
                    out,
                );
                collect_ampere_hi_cbs(
                    def_map,
                    blocks,
                    blk_index,
                    *op.source(1),
                    depth - 1,
                    visited,
                    out,
                );
            }
            Instruction::SUBTRACT | Instruction::COPY => {
                collect_ampere_hi_cbs(
                    def_map,
                    blocks,
                    blk_index,
                    *op.source(0),
                    depth - 1,
                    visited,
                    out,
                );
            }
            _ => {}
        }
    } else if let Some(phi) = def_map.phi(opnd) {
        for idx in 0..phi.sources_count() {
            collect_ampere_hi_cbs(
                def_map,
                blocks,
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
    def_map: &DefMap,
    blocks: &[BasicBlock],
    blk_index: usize,
    global_address_high: Operand,
    cb_slot: i32,
    cb_offset: i32,
) -> bool {
    let mut visited = HashSet::new();
    let mut hi_cbs = Vec::new();
    collect_ampere_hi_cbs(
        def_map,
        blocks,
        blk_index,
        global_address_high,
        32,
        &mut visited,
        &mut hi_cbs,
    );
    hi_cbs.contains(&(cb_slot, cb_offset + 1))
}

/// Traces an Ampere 64-bit address `(lo, hi)` back to its **root** 64-bit
/// constant-buffer base pointer `(cb[s][o], cb[s][o+1])`, skipping 64-bit CB
/// stride/delta words added on top of an already-based pointer or on loop-Phi
/// back-edges (e.g. DLSS 3x3 conv `phi = Phi(c0[0x58] + off, phi + c0[0x84..])`).
fn find_root_base_address_cb_ampere(
    gts_ctx: &GtsContext,
    def_map: &DefMap,
    blocks: &[BasicBlock],
    blk_index: usize,
    global_address: Operand,
    global_address_high: Operand,
) -> RootCb {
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
        def_map: &DefMap,
        blocks: &[BasicBlock],
        blk_index: usize,
        opnd: Operand,
        depth: usize,
        visited: &mut HashSet<i32>,
        out: &mut HashSet<(i32, i32)>,
    ) {
        if depth == 0 {
            return;
        }
        let opnd = utils::find_last_operation(opnd, blocks, blk_index, def_map.phi_nodes(), true);
        if opnd.op_type == OperandType::ConstantBuffer {
            out.insert((opnd.cbuf_slot(), opnd.cbuf_offset()));
            return;
        }
        if opnd.op_type != OperandType::LocalVariable || !visited.insert(opnd.value) {
            return;
        }
        if let Some(op) = def_map.operation(opnd) {
            match op.inst {
                Instruction::ADD | Instruction::SUBTRACT => {
                    mark_expr_cbs(
                        def_map,
                        blocks,
                        blk_index,
                        *op.source(0),
                        depth - 1,
                        visited,
                        out,
                    );
                    mark_expr_cbs(
                        def_map,
                        blocks,
                        blk_index,
                        *op.source(1),
                        depth - 1,
                        visited,
                        out,
                    );
                }
                Instruction::COPY => {
                    mark_expr_cbs(
                        def_map,
                        blocks,
                        blk_index,
                        *op.source(0),
                        depth - 1,
                        visited,
                        out,
                    );
                }
                _ => {}
            }
        } else if let Some(phi) = def_map.phi(opnd) {
            for idx in 0..phi.sources_count() {
                mark_expr_cbs(
                    def_map,
                    blocks,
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
        def_map: &DefMap,
        blocks: &[BasicBlock],
        blk_index: usize,
        opnd: Operand,
        depth: usize,
        in_stack: &mut HashSet<i32>,
        non_cycle_memo: &mut HashSet<i32>,
        delta_cbs: &mut HashSet<(i32, i32)>,
    ) -> bool {
        if depth == 0 {
            return false;
        }
        let opnd = utils::find_last_operation(opnd, blocks, blk_index, def_map.phi_nodes(), true);
        if opnd.op_type != OperandType::LocalVariable {
            return false;
        }
        if in_stack.contains(&opnd.value) {
            return true;
        }
        if non_cycle_memo.contains(&opnd.value) {
            return false;
        }
        in_stack.insert(opnd.value);

        let reaches_cycle = if let Some(op) = def_map.operation(opnd) {
            match op.inst {
                Instruction::ADD => {
                    let s0 = utils::find_last_operation(
                        *op.source(0),
                        blocks,
                        blk_index,
                        def_map.phi_nodes(),
                        true,
                    );
                    let s1 = utils::find_last_operation(
                        *op.source(1),
                        blocks,
                        blk_index,
                        def_map.phi_nodes(),
                        true,
                    );
                    if s0.op_type == OperandType::ConstantBuffer && s0 == s1 {
                        delta_cbs.insert((s0.cbuf_slot(), s0.cbuf_offset()));
                    }
                    let c0 = collect_delta_cbs(
                        def_map,
                        blocks,
                        blk_index,
                        s0,
                        depth - 1,
                        in_stack,
                        non_cycle_memo,
                        delta_cbs,
                    );
                    let c1 = collect_delta_cbs(
                        def_map,
                        blocks,
                        blk_index,
                        s1,
                        depth - 1,
                        in_stack,
                        non_cycle_memo,
                        delta_cbs,
                    );
                    if c0 && !c1 {
                        let mut vis = HashSet::new();
                        mark_expr_cbs(def_map, blocks, blk_index, s1, 16, &mut vis, delta_cbs);
                    } else if c1 && !c0 {
                        let mut vis = HashSet::new();
                        mark_expr_cbs(def_map, blocks, blk_index, s0, 16, &mut vis, delta_cbs);
                    }
                    c0 || c1
                }
                Instruction::SUBTRACT => {
                    let c0 = collect_delta_cbs(
                        def_map,
                        blocks,
                        blk_index,
                        *op.source(0),
                        depth - 1,
                        in_stack,
                        non_cycle_memo,
                        delta_cbs,
                    );
                    if c0 {
                        let mut vis = HashSet::new();
                        mark_expr_cbs(
                            def_map,
                            blocks,
                            blk_index,
                            *op.source(1),
                            16,
                            &mut vis,
                            delta_cbs,
                        );
                    }
                    c0
                }
                Instruction::COPY => collect_delta_cbs(
                    def_map,
                    blocks,
                    blk_index,
                    *op.source(0),
                    depth - 1,
                    in_stack,
                    non_cycle_memo,
                    delta_cbs,
                ),
                Instruction::MULTIPLY
                | Instruction::SHIFT_LEFT
                | Instruction::SHIFT_RIGHT_S32
                | Instruction::SHIFT_RIGHT_U32 => {
                    for idx in 0..op.sources_count() {
                        let s = utils::find_last_operation(
                            *op.source(idx),
                            blocks,
                            blk_index,
                            def_map.phi_nodes(),
                            true,
                        );
                        if s.op_type == OperandType::ConstantBuffer {
                            delta_cbs.insert((s.cbuf_slot(), s.cbuf_offset()));
                        }
                    }
                    false
                }
                _ => false,
            }
        } else if let Some(phi) = def_map.phi(opnd) {
            let mut any_cycle = false;
            for idx in 0..phi.sources_count() {
                if collect_delta_cbs(
                    def_map,
                    blocks,
                    phi.block(idx),
                    *phi.source(idx),
                    depth - 1,
                    in_stack,
                    non_cycle_memo,
                    delta_cbs,
                ) {
                    any_cycle = true;
                }
            }
            any_cycle
        } else {
            false
        };

        in_stack.remove(&opnd.value);
        if !reaches_cycle {
            non_cycle_memo.insert(opnd.value);
        }
        reaches_cycle
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_root(
        gts_ctx: &GtsContext,
        def_map: &DefMap,
        blocks: &[BasicBlock],
        blk_index: usize,
        opnd: Operand,
        depth: usize,
        hi_cbs: &[(i32, i32)],
        delta_cbs: &HashSet<(i32, i32)>,
        in_stack: &mut HashSet<i32>,
        memo: &mut HashMap<i32, RootCb>,
    ) -> RootCb {
        if depth == 0 {
            return RootCb::None;
        }
        let opnd = utils::find_last_operation(opnd, blocks, blk_index, def_map.phi_nodes(), true);
        if opnd.op_type == OperandType::ConstantBuffer {
            let slot = opnd.cbuf_slot();
            let off = opnd.cbuf_offset();
            if (off & 1) == 0
                && !delta_cbs.contains(&(slot, off))
                && hi_cbs.contains(&(slot, off + 1))
            {
                return RootCb::Found(slot, off);
            }
            return RootCb::None;
        }
        if opnd.op_type != OperandType::LocalVariable {
            return RootCb::None;
        }
        if in_stack.contains(&opnd.value) {
            return RootCb::Cycle;
        }
        if let Some(&cached) = memo.get(&opnd.value) {
            return cached;
        }
        in_stack.insert(opnd.value);

        let res = if let Some(op) = def_map.operation(opnd) {
            match op.inst {
                Instruction::ADD => {
                    let s0 = utils::find_last_operation(
                        *op.source(0),
                        blocks,
                        blk_index,
                        def_map.phi_nodes(),
                        true,
                    );
                    let s1 = utils::find_last_operation(
                        *op.source(1),
                        blocks,
                        blk_index,
                        def_map.phi_nodes(),
                        true,
                    );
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
                                def_map,
                                blocks,
                                blk_index,
                                s0,
                                depth - 1,
                                hi_cbs,
                                delta_cbs,
                                in_stack,
                                memo,
                            );
                            match r0 {
                                RootCb::None => walk_root(
                                    gts_ctx,
                                    def_map,
                                    blocks,
                                    blk_index,
                                    s1,
                                    depth - 1,
                                    hi_cbs,
                                    delta_cbs,
                                    in_stack,
                                    memo,
                                ),
                                other => other,
                            }
                        }
                        (true, false) => {
                            let r1 = walk_root(
                                gts_ctx,
                                def_map,
                                blocks,
                                blk_index,
                                s1,
                                depth - 1,
                                hi_cbs,
                                delta_cbs,
                                in_stack,
                                memo,
                            );
                            match r1 {
                                RootCb::None => walk_root(
                                    gts_ctx,
                                    def_map,
                                    blocks,
                                    blk_index,
                                    s0,
                                    depth - 1,
                                    hi_cbs,
                                    delta_cbs,
                                    in_stack,
                                    memo,
                                ),
                                other => other,
                            }
                        }
                        _ => {
                            let r0 = walk_root(
                                gts_ctx,
                                def_map,
                                blocks,
                                blk_index,
                                s0,
                                depth - 1,
                                hi_cbs,
                                delta_cbs,
                                in_stack,
                                memo,
                            );
                            let r1 = walk_root(
                                gts_ctx,
                                def_map,
                                blocks,
                                blk_index,
                                s1,
                                depth - 1,
                                hi_cbs,
                                delta_cbs,
                                in_stack,
                                memo,
                            );
                            match (r0, r1) {
                                (RootCb::Cycle, _) | (_, RootCb::Cycle) => RootCb::Cycle,
                                (RootCb::Ambiguous, _) | (_, RootCb::Ambiguous) => {
                                    RootCb::Ambiguous
                                }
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
                    def_map,
                    blocks,
                    blk_index,
                    *op.source(0),
                    depth - 1,
                    hi_cbs,
                    delta_cbs,
                    in_stack,
                    memo,
                ),
                _ => {
                    let mem =
                        find_base_address_cb_from_memory(gts_ctx, def_map, Some(op), 0, false);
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
        } else if let Some(phi) = def_map.phi(opnd) {
            let mut acc = RootCb::Cycle;
            for idx in 0..phi.sources_count() {
                let r = walk_root(
                    gts_ctx,
                    def_map,
                    blocks,
                    phi.block(idx),
                    *phi.source(idx),
                    depth - 1,
                    hi_cbs,
                    delta_cbs,
                    in_stack,
                    memo,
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

        in_stack.remove(&opnd.value);
        // Only cache cycle-free results so a node visited along a cycle back-edge
        // never poisons a later visit from outside the cycle.
        if res != RootCb::Cycle {
            memo.insert(opnd.value, res);
        }
        res
    }

    let mut hi_visited = HashSet::new();
    let mut hi_cbs = Vec::new();
    collect_ampere_hi_cbs(
        def_map,
        blocks,
        blk_index,
        global_address_high,
        32,
        &mut hi_visited,
        &mut hi_cbs,
    );
    if hi_cbs.is_empty() {
        return RootCb::None;
    }

    let mut delta_in_stack = HashSet::new();
    let mut delta_non_cycle = HashSet::new();
    let mut delta_cbs = HashSet::new();
    collect_delta_cbs(
        def_map,
        blocks,
        blk_index,
        global_address,
        32,
        &mut delta_in_stack,
        &mut delta_non_cycle,
        &mut delta_cbs,
    );

    let mut in_stack = HashSet::new();
    let mut memo = HashMap::new();
    walk_root(
        gts_ctx,
        def_map,
        blocks,
        blk_index,
        global_address,
        32,
        &hi_cbs,
        &delta_cbs,
        &mut in_stack,
        &mut memo,
    )
}

/// Deep recursive search over nested `ADD` / `SUBTRACT` / `COPY` chains (common
/// in Ampere shaders that add multiple uniform/register offsets to a 64-bit
/// constant-buffer base address). Uses the high 32-bit address operand (when
/// available) to disambiguate the true 64-bit base pointer `(cb[s][o], cb[s][o+1])`
/// from any scalar uniform offsets added to the low word.
fn find_unique_base_address_cb_deep(
    gts_ctx: &GtsContext,
    def_map: &DefMap,
    blocks: &[BasicBlock],
    blk_index: usize,
    global_address: Operand,
    global_address_high: Option<Operand>,
) -> SearchResult {
    #[allow(clippy::too_many_arguments)]
    fn collect_cb_candidates(
        gts_ctx: &GtsContext,
        def_map: &DefMap,
        blocks: &[BasicBlock],
        blk_index: usize,
        opnd: Operand,
        depth: usize,
        allow_odd: bool,
        visited: &mut HashSet<i32>,
        out: &mut Vec<(i32, i32)>,
    ) {
        if depth == 0 {
            return;
        }
        let opnd = utils::find_last_operation(opnd, blocks, blk_index, def_map.phi_nodes(), true);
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
        if let Some(op) = def_map.operation(opnd) {
            match op.inst {
                Instruction::ADD => {
                    collect_cb_candidates(
                        gts_ctx,
                        def_map,
                        blocks,
                        blk_index,
                        *op.source(0),
                        depth - 1,
                        allow_odd,
                        visited,
                        out,
                    );
                    collect_cb_candidates(
                        gts_ctx,
                        def_map,
                        blocks,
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
                        def_map,
                        blocks,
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
                            find_base_address_cb_from_memory(gts_ctx, def_map, Some(op), 0, false);
                        if mem.found() {
                            let pair = (mem.sb_cb_slot, mem.sb_cb_offset);
                            if !out.contains(&pair) {
                                out.push(pair);
                            }
                        }
                    }
                }
            }
        } else if let Some(phi) = def_map.phi(opnd) {
            for idx in 0..phi.sources_count() {
                collect_cb_candidates(
                    gts_ctx,
                    def_map,
                    blocks,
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

    let mut lo_visited = HashSet::new();
    let mut lo_cbs = Vec::new();
    collect_cb_candidates(
        gts_ctx,
        def_map,
        blocks,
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
        let mut hi_visited = HashSet::new();
        let mut hi_cbs = Vec::new();
        collect_cb_candidates(
            gts_ctx,
            def_map,
            blocks,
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
    def_map: &DefMap,
    operation: Option<&Operation>,
    const_offset: i32,
    needs_offset: bool,
) -> SearchResult {
    if let Some(op) = operation {
        if let Some((mem_type, base_offset, co)) = try_get_memory_offsets(def_map, op) {
            if let Some(result) = gts_ctx.try_get_memory_target_cb(mem_type, base_offset, co) {
                if result.offset.is_some() || !needs_offset {
                    if const_offset != 0 {
                        return SearchResult::with_offset(
                            result.sb_cb_slot,
                            result.sb_cb_offset,
                            result.offset.unwrap(),
                            result.const_offset + const_offset,
                        );
                    }
                    return result;
                }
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
    def_map: &DefMap,
    operation: &Operation,
) -> Option<(LsMemoryType, Operand, i32)> {
    if matches!(operation.inst, Instruction::LOAD | Instruction::STORE) {
        if operation.storage_kind == StorageKind::SharedMemory {
            return try_get_shared_memory_offsets(def_map, operation);
        }
        if operation.storage_kind == StorageKind::LocalMemory {
            return try_get_local_memory_offset(operation);
        }
    }
    None
}

fn try_get_shared_memory_offsets(
    def_map: &DefMap,
    operation: &Operation,
) -> Option<(LsMemoryType, Operand, i32)> {
    // The byte offset is right shifted by 2 to get the 32-bit word offset,
    // so we want to get the byte offset back, since each one of those word
    // offsets are a new "local variable" which will not match.
    let shift_op = def_map.operation(*operation.source(1))?;

    if shift_op.inst != Instruction::SHIFT_RIGHT_U32
        || shift_op.source(1).op_type != OperandType::Constant
        || shift_op.source(1).value != 2
    {
        return None;
    }

    let mut base_offset = *shift_op.source(0);
    let mut const_offset = 0i32;

    // Check if we have a constant offset being added to the base offset.
    if let Some(add_op) = def_map.operation(base_offset) {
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

/// The pass's equivalent of the C# `Operand.AsgOp` back-reference: the
/// defining node of every SSA local, snapshotted over all blocks before the
/// pass starts mutating them.
///
/// The snapshot is faithful to reading the live back-reference because this
/// pass only (a) replaces global load/store nodes in place and (b) inserts
/// new operations whose destinations are fresh locals: the address
/// computations and phi nodes these queries walk are never mutated. The one
/// def that *can* change under C# -- a global load later replaced by a
/// storage op or turned into a copy -- is matched by neither the `ADD` checks
/// nor [`try_get_memory_offsets`] in either its pre- or post-replacement
/// form, so both readings return the same result.
struct DefMap {
    ops: HashMap<i32, Operation>,
    /// Phi index (into [`Self::phi_list`]) by destination local id.
    phis: HashMap<i32, usize>,
    phi_list: Vec<PhiNode>,
}

impl DefMap {
    fn build(blocks: &[BasicBlock]) -> Self {
        let mut ops = HashMap::new();
        let mut phis = HashMap::new();
        let mut phi_list = Vec::new();
        for block in blocks {
            for node in &block.operations {
                // `as_operation` also yields the inner op of a texture node,
                // mirroring C# where `TextureOperation : Operation` makes the
                // `AsgOp as Operation` cast succeed for texture defs.
                if let Some(op) = node.as_operation() {
                    // C# sets `AsgOp` on every destination operand.
                    for dest in &op.dests {
                        if dest.op_type == OperandType::LocalVariable {
                            ops.insert(dest.value, op.clone());
                        }
                    }
                } else if let IrNode::Phi(phi) = node {
                    if let Some(dest) = phi.dest {
                        if dest.op_type == OperandType::LocalVariable {
                            phis.insert(dest.value, phi_list.len());
                            phi_list.push(phi.clone());
                        }
                    }
                }
            }
        }
        Self {
            ops,
            phis,
            phi_list,
        }
    }

    /// C# `operand.AsgOp as Operation`: the defining operation, or `None`
    /// when the operand is not a local or is defined by a phi node.
    fn operation(&self, operand: Operand) -> Option<&Operation> {
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        self.ops.get(&operand.value)
    }

    /// C# `operand.AsgOp as PhiNode`: the defining phi node, if any.
    fn phi(&self, operand: Operand) -> Option<&PhiNode> {
        if operand.op_type != OperandType::LocalVariable {
            return None;
        }
        self.phis.get(&operand.value).map(|&i| &self.phi_list[i])
    }

    /// Every phi node in the function, for [`utils::find_last_operation`].
    fn phi_nodes(&self) -> &[PhiNode] {
        &self.phi_list
    }
}
