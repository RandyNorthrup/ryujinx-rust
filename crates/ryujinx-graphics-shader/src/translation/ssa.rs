// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SSA (Static Single Assignment) construction.
//!
//! Two-pass algorithm:
//! - Pass 1: Rename register operands within each block to local variables,
//!   then mark phi-function placement via dominance frontiers.
//! - Pass 2: Resolve cross-block register references by walking the
//!   dominator tree and materializing phi nodes on demand.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::hash::BuildHasherDefault;

use crate::ir::{
    BasicBlock, IrNode, Operand, OperandType, PhiNode, Register, RegisterType, register_consts,
};
use crate::translation::optimizations::def_index::LocalHasher;

/// Total number of GPRs + predicates for the flat register key space.
const GPRS_AND_PREDS_COUNT: i32 = register_consts::GPRS_COUNT + register_consts::PREDS_COUNT;
/// Total number of GPRs + predicates + flags.
const GPRS_PREDS_FLAGS_COUNT: i32 = GPRS_AND_PREDS_COUNT + register_consts::FLAGS_COUNT;
/// Total number of GPRs + predicates + flags + uniform GPRs.
const UP_BASE_COUNT: i32 = GPRS_PREDS_FLAGS_COUNT + register_consts::UNIFORM_GPRS_COUNT;
/// Flat key base for dynamically-sized shadow registers (`RegisterType::Shadow`).
const SHADOW_BASE_COUNT: i32 = UP_BASE_COUNT + register_consts::UNIFORM_PREDS_COUNT;

/// Per-block definition map for the global SSA rename.
struct DefMap {
    map: HashMap<Register, Operand, BuildHasherDefault<LocalHasher>>,
    phi_masks: Vec<u64>,
}

#[allow(clippy::cast_sign_loss)]
impl DefMap {
    fn new(total_keys: usize) -> Self {
        let mask_count = total_keys.div_ceil(64);
        Self {
            map: HashMap::default(),
            phi_masks: vec![0u64; mask_count],
        }
    }

    fn try_add_operand(&mut self, reg: Register, operand: Operand) -> bool {
        match self.map.entry(reg) {
            Entry::Occupied(_) => false,
            Entry::Vacant(entry) => {
                entry.insert(operand);
                true
            }
        }
    }

    fn get_operand(&self, reg: Register) -> Option<&Operand> {
        self.map.get(&reg)
    }

    /// Marks that a phi for `reg` is needed. Returns `true` if newly added.
    fn add_phi(&mut self, reg: Register) -> bool {
        let key = get_key_from_register(reg);
        let index = (key / 64) as usize;
        let bit = key & 63;
        let mask = 1u64 << bit;

        if (self.phi_masks[index] & mask) != 0 {
            return false;
        }
        self.phi_masks[index] |= mask;
        true
    }

    fn has_phi(&self, reg: Register) -> bool {
        let key = get_key_from_register(reg);
        let index = (key / 64) as usize;
        let bit = key & 63;
        (self.phi_masks[index] & (1u64 << bit)) != 0
    }
}

/// Per-block fast local definition map (flat array indexed by register key).
struct LocalDefMap {
    map: Vec<Option<Operand>>,
    uses: Vec<i32>,
    use_count: usize,
}

#[allow(clippy::cast_sign_loss)]
impl LocalDefMap {
    fn new(total_keys: usize) -> Self {
        Self {
            map: vec![None; total_keys],
            uses: vec![0; total_keys],
            use_count: 0,
        }
    }

    fn get(&self, key: i32) -> Option<Operand> {
        self.map[key as usize]
    }

    fn add(&mut self, key: i32, operand: Operand) {
        let k = key as usize;
        if self.map[k].is_none() {
            self.uses[self.use_count] = key;
            self.use_count += 1;
        }
        self.map[k] = Some(operand);
    }

    fn get_use(&self, index: usize) -> (i32, Operand) {
        let key = self.uses[index];
        (key, self.map[key as usize].expect("use must be defined"))
    }

    fn clear(&mut self) {
        for i in 0..self.use_count {
            self.map[self.uses[i] as usize] = None;
        }
        self.use_count = 0;
    }
}

/// A definition: the block where it occurs and the local operand.
struct Definition {
    block_idx: usize,
    local: Operand,
}

/// Performs SSA construction on the given basic blocks.
///
/// This renames all register operands to local SSA variables and inserts
/// phi nodes at dominance frontiers. Requires that dominance information
/// (`immediate_dominator`, `dominance_frontiers`) is already computed on
/// each block.
///
/// Fresh locals are drawn from the same global allocator as emitter-created
/// locals (`emitter_context::local`), mirroring C# where every local comes
/// from `OperandHelper.Local()`; ids must never collide across the two.
pub fn rename(blocks: &mut [BasicBlock]) {
    let block_count = blocks.len();
    let total_keys = compute_total_register_keys(blocks);
    let mut global_defs: Vec<DefMap> = (0..block_count).map(|_| DefMap::new(total_keys)).collect();
    let mut local_defs = LocalDefMap::new(total_keys);
    let mut phi_queue: VecDeque<usize> = VecDeque::new();

    // Pass 1: rename within blocks, place phi markers.
    for blk_index in 0..block_count {
        // Rename sources, then defs within this block.
        for op_index in 0..blocks[blk_index].operations.len() {
            // Texture operations are operations too (C# `TextureOperation`
            // subclasses `Operation`, so `node is Operation` matches both).
            if let Some(operation) = blocks[blk_index].operations[op_index].as_operation_mut() {
                // Rename sources.
                for src_i in 0..operation.sources.len() {
                    let src = operation.sources[src_i];
                    if src.op_type == OperandType::Register {
                        let key = get_key_from_register(src.register());
                        if let Some(local) = local_defs.get(key) {
                            operation.sources[src_i] = local;
                        }
                    }
                }

                // Rename dests.
                for dest_i in 0..operation.dests.len() {
                    let dest = operation.dests[dest_i];
                    if dest.op_type == OperandType::Register {
                        let local = crate::translation::emitter_context::local();
                        let key = get_key_from_register(dest.register());
                        local_defs.add(key, local);
                        operation.dests[dest_i] = local;
                    }
                }
            }
        }

        // Propagate local defs to global map and mark phi placements.
        let local_uses = local_defs.use_count;
        for index in 0..local_uses {
            let (key, local) = local_defs.get_use(index);
            let reg = get_register_from_key(key);

            global_defs[blk_index].try_add_operand(reg, local);

            phi_queue.push_back(blk_index);

            while let Some(df_block) = phi_queue.pop_front() {
                for &frontier_idx in &blocks[df_block].dominance_frontiers {
                    if global_defs[frontier_idx].add_phi(reg) {
                        phi_queue.push_back(frontier_idx);
                    }
                }
            }
        }

        local_defs.clear();
    }

    // Pass 2: rename cross-block register references.
    //
    // C# iterates linked-list nodes, so phi insertion never disturbs the
    // node being visited. Here the phis are collected per block, and only
    // inserted once all references are resolved. Resolution never reads the
    // operations of a block, so it cannot tell the difference.
    let mut pending_phis: Vec<Vec<IrNode>> = vec![Vec::new(); block_count];
    for blk_index in 0..block_count {
        let mut operations = std::mem::take(&mut blocks[blk_index].operations);
        for node in &mut operations {
            let Some(operation) = node.as_operation_mut() else {
                continue;
            };
            for src in &mut operation.sources {
                // Most sources are locals and constants by now.
                if src.op_type != OperandType::Register {
                    continue;
                }
                let reg = src.register();
                let key = get_key_from_register(reg);
                *src = local_defs.get(key).unwrap_or_else(|| {
                    let operand = find_definition_for_curr(
                        &mut global_defs,
                        blocks,
                        &mut pending_phis,
                        blk_index,
                        reg,
                    );
                    local_defs.add(key, operand);
                    operand
                });
            }
        }
        blocks[blk_index].operations = operations;

        local_defs.clear();
    }

    for (block, phis) in blocks.iter_mut().zip(pending_phis) {
        insert_phis_into_block(block, phis);
    }
}

fn find_definition_for_curr(
    global_defs: &mut [DefMap],
    blocks: &[BasicBlock],
    pending_phis: &mut [Vec<IrNode>],
    current: usize,
    reg: Register,
) -> Operand {
    if global_defs[current].has_phi(reg) {
        return insert_phi(global_defs, blocks, pending_phis, current, reg);
    }

    if let Some(idom) = blocks[current].immediate_dominator {
        if idom != current {
            return find_definition(global_defs, blocks, pending_phis, idom, reg);
        }
    }

    Operand::undefined()
}

/// Walks `immediate_dominator` starting at `start` for `reg`.
/// Returns `Ok(def)` if an existing definition or undefined root is reached,
/// or `Err(phi_block_idx)` if a new phi node must be materialized at `phi_block_idx`.
fn resolve_without_phi(
    global_defs: &[DefMap],
    blocks: &[BasicBlock],
    start: usize,
    reg: Register,
) -> Result<Definition, usize> {
    let mut block_idx = start;

    loop {
        if let Some(last_def) = global_defs[block_idx].get_operand(reg).copied() {
            return Ok(Definition {
                block_idx,
                local: last_def,
            });
        }

        if global_defs[block_idx].has_phi(reg) {
            return Err(block_idx);
        }

        match blocks[block_idx].immediate_dominator {
            Some(idom) if idom != block_idx => block_idx = idom,
            _ => break,
        }
    }

    Ok(Definition {
        block_idx: start,
        local: Operand::undefined(),
    })
}

fn find_definition(
    global_defs: &mut [DefMap],
    blocks: &[BasicBlock],
    pending_phis: &mut [Vec<IrNode>],
    start: usize,
    reg: Register,
) -> Operand {
    match resolve_without_phi(global_defs, blocks, start, reg) {
        Ok(def) => def.local,
        Err(phi_block) => insert_phi(global_defs, blocks, pending_phis, phi_block, reg),
    }
}

/// Iteratively materializes the phi node at `root_block_idx` and any transitively
/// required predecessor phi nodes using an explicit heap stack so deeply nested
/// Switch 2 / Ampere uber-shaders (thousands of blocks) never overflow the call stack.
///
/// The finished nodes are appended to the `pending_phis` of their block.
fn insert_phi(
    global_defs: &mut [DefMap],
    blocks: &[BasicBlock],
    pending_phis: &mut [Vec<IrNode>],
    root_block_idx: usize,
    reg: Register,
) -> Operand {
    struct PhiFrame<'a> {
        block_idx: usize,
        phi: PhiNode,
        preds: std::slice::Iter<'a, usize>,
    }

    fn push_frame<'a>(
        global_defs: &mut [DefMap],
        blocks: &'a [BasicBlock],
        stack: &mut Vec<PhiFrame<'a>>,
        block_idx: usize,
        reg: Register,
    ) -> Operand {
        let local = crate::translation::emitter_context::local();
        // Record in global defs before resolving predecessors (breaks cycles).
        global_defs[block_idx].try_add_operand(reg, local);
        stack.push(PhiFrame {
            block_idx,
            phi: PhiNode::new(local),
            preds: blocks[block_idx].predecessors.iter(),
        });
        local
    }

    let mut stack: Vec<PhiFrame<'_>> = Vec::new();
    let root_local = push_frame(global_defs, blocks, &mut stack, root_block_idx, reg);

    while let Some(frame) = stack.last_mut() {
        if let Some(&pred) = frame.preds.next() {
            match resolve_without_phi(global_defs, blocks, pred, reg) {
                Ok(def) => frame.phi.add_source(def.block_idx, def.local),
                Err(child_phi_block) => {
                    let child_local =
                        push_frame(global_defs, blocks, &mut stack, child_phi_block, reg);
                    let parent_idx = stack.len() - 2;
                    stack[parent_idx]
                        .phi
                        .add_source(child_phi_block, child_local);
                }
            }
        } else if let Some(done) = stack.pop() {
            pending_phis[done.block_idx].push(IrNode::Phi(done.phi));
        }
    }

    root_local
}

/// Inserts phi nodes into the block, after any existing phi nodes.
fn insert_phis_into_block(block: &mut BasicBlock, phis: Vec<IrNode>) {
    if phis.is_empty() {
        return;
    }
    let insert_pos = block
        .operations
        .iter()
        .take_while(|node| matches!(node, IrNode::Phi(_)))
        .count();
    block.operations.splice(insert_pos..insert_pos, phis);
}

/// Computes the flat key space size needed for all fixed registers plus the
/// highest `RegisterType::Shadow` index referenced anywhere in `blocks`.
#[allow(clippy::cast_sign_loss)]
fn compute_total_register_keys(blocks: &[BasicBlock]) -> usize {
    let mut max_shadow_count: i32 = 0;
    for block in blocks {
        for node in &block.operations {
            if let Some(op) = node.as_operation() {
                for &operand in op.sources.iter().chain(op.dests.iter()) {
                    if operand.op_type == OperandType::Register {
                        let reg = operand.register();
                        if reg.reg_type == RegisterType::Shadow {
                            max_shadow_count = max_shadow_count.max(reg.index + 1);
                        }
                    }
                }
            }
        }
    }
    (SHADOW_BASE_COUNT + max_shadow_count) as usize
}

/// Maps a register to a flat index in the key space.
const fn get_key_from_register(reg: Register) -> i32 {
    match reg.reg_type {
        RegisterType::Gpr => reg.index,
        RegisterType::Predicate => register_consts::GPRS_COUNT + reg.index,
        RegisterType::Flag => GPRS_AND_PREDS_COUNT + reg.index,
        RegisterType::Uniform => GPRS_PREDS_FLAGS_COUNT + reg.index,
        RegisterType::UniformPredicate => UP_BASE_COUNT + reg.index,
        RegisterType::Shadow => SHADOW_BASE_COUNT + reg.index,
    }
}

/// Maps a flat key back to a [`Register`].
const fn get_register_from_key(key: i32) -> Register {
    if key < register_consts::GPRS_COUNT {
        Register::new(key, RegisterType::Gpr)
    } else if key < GPRS_AND_PREDS_COUNT {
        Register::new(key - register_consts::GPRS_COUNT, RegisterType::Predicate)
    } else if key < GPRS_PREDS_FLAGS_COUNT {
        Register::new(key - GPRS_AND_PREDS_COUNT, RegisterType::Flag)
    } else if key < UP_BASE_COUNT {
        Register::new(key - GPRS_PREDS_FLAGS_COUNT, RegisterType::Uniform)
    } else if key < SHADOW_BASE_COUNT {
        Register::new(key - UP_BASE_COUNT, RegisterType::UniformPredicate)
    } else {
        Register::new(key - SHADOW_BASE_COUNT, RegisterType::Shadow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::{SamplerType, TextureFormat};
    use crate::ir::{CommentNode, Instruction, Operation, TextureFlags, TextureOperation};
    use crate::translation::control_flow_graph::ControlFlowGraph;
    use crate::translation::dominance::{find_dominance_frontiers, find_dominators};
    use crate::translation::emitter_context::local;
    use crate::translation::optimizations::def_index::random_ir::Rng;

    /// The construction as a direct port: every phi is inserted into its block
    /// as soon as it is complete, and references are resolved one operation at a
    /// time around the insertions.
    mod immediate_insertion {
        use super::*;

        pub fn rename(blocks: &mut [BasicBlock]) {
            let total_keys = compute_total_register_keys(blocks);
            let mut global_defs: Vec<DefMap> =
                blocks.iter().map(|_| DefMap::new(total_keys)).collect();
            let mut local_defs = LocalDefMap::new(total_keys);

            for blk_index in 0..blocks.len() {
                for node in &mut blocks[blk_index].operations {
                    let Some(operation) = node.as_operation_mut() else {
                        continue;
                    };
                    for src in &mut operation.sources {
                        if src.op_type == OperandType::Register {
                            let key = get_key_from_register(src.register());
                            *src = local_defs.get(key).unwrap_or(*src);
                        }
                    }
                    for dest in &mut operation.dests {
                        if dest.op_type == OperandType::Register {
                            let key = get_key_from_register(dest.register());
                            *dest = local();
                            local_defs.add(key, *dest);
                        }
                    }
                }
                for index in 0..local_defs.use_count {
                    let (key, operand) = local_defs.get_use(index);
                    let reg = get_register_from_key(key);
                    global_defs[blk_index].try_add_operand(reg, operand);
                    let mut phi_queue = VecDeque::from([blk_index]);
                    while let Some(df_block) = phi_queue.pop_front() {
                        for frontier_idx in blocks[df_block].dominance_frontiers.clone() {
                            if global_defs[frontier_idx].add_phi(reg) {
                                phi_queue.push_back(frontier_idx);
                            }
                        }
                    }
                }
                local_defs.clear();
            }

            for blk_index in 0..blocks.len() {
                let mut op_index = 0;
                while op_index < blocks[blk_index].operations.len() {
                    let sources = blocks[blk_index].operations[op_index]
                        .as_operation()
                        .map_or_else(Vec::new, |operation| operation.sources.clone());
                    for (src_index, src) in sources.into_iter().enumerate() {
                        if src.op_type != OperandType::Register {
                            continue;
                        }
                        let reg = src.register();
                        let key = get_key_from_register(reg);
                        let len_before = blocks[blk_index].operations.len();
                        let resolved = local_defs.get(key).unwrap_or_else(|| {
                            find_definition_for_curr(&mut global_defs, blocks, blk_index, reg)
                        });
                        local_defs.add(key, resolved);
                        op_index += blocks[blk_index].operations.len() - len_before;
                        if let Some(operation) =
                            blocks[blk_index].operations[op_index].as_operation_mut()
                        {
                            operation.sources[src_index] = resolved;
                        }
                    }
                    op_index += 1;
                }
                local_defs.clear();
            }
        }

        fn find_definition_for_curr(
            global_defs: &mut [DefMap],
            blocks: &mut [BasicBlock],
            current: usize,
            reg: Register,
        ) -> Operand {
            if global_defs[current].has_phi(reg) {
                return insert_phi(global_defs, blocks, current, reg);
            }
            blocks[current]
                .immediate_dominator
                .filter(|&idom| idom != current)
                .map_or_else(Operand::undefined, |idom| {
                    find_definition(global_defs, blocks, idom, reg).local
                })
        }

        fn find_definition(
            global_defs: &mut [DefMap],
            blocks: &mut [BasicBlock],
            start: usize,
            reg: Register,
        ) -> Definition {
            match resolve_without_phi(global_defs, blocks, start, reg) {
                Ok(definition) => definition,
                Err(block_idx) => Definition {
                    block_idx,
                    local: insert_phi(global_defs, blocks, block_idx, reg),
                },
            }
        }

        fn insert_phi(
            global_defs: &mut [DefMap],
            blocks: &mut [BasicBlock],
            block_idx: usize,
            reg: Register,
        ) -> Operand {
            let dest = local();
            global_defs[block_idx].try_add_operand(reg, dest);
            let mut phi = PhiNode::new(dest);
            for pred in blocks[block_idx].predecessors.clone() {
                let definition = find_definition(global_defs, blocks, pred, reg);
                phi.add_source(definition.block_idx, definition.local);
            }
            let block = &mut blocks[block_idx];
            let insert_pos = leading_phis(block).count();
            block.operations.insert(insert_pos, IrNode::Phi(phi));
            dest
        }
    }

    fn leading_phis(block: &BasicBlock) -> impl Iterator<Item = &PhiNode> {
        block.operations.iter().map_while(|node| match node {
            IrNode::Phi(phi) => Some(phi),
            _ => None,
        })
    }

    /// Builds blocks from `(operations, next, branch)`, with dominance computed.
    fn build(contents: Vec<(Vec<IrNode>, Option<usize>, Option<usize>)>) -> Vec<BasicBlock> {
        let mut blocks: Vec<_> = (0..contents.len()).map(BasicBlock::with_index).collect();
        for (index, (operations, next, branch)) in contents.into_iter().enumerate() {
            blocks[index].operations = operations;
            blocks[index].set_next(next);
            blocks[index].set_branch(branch);
            for successor in next.into_iter().chain(branch) {
                blocks[successor].add_predecessor(index);
            }
        }
        let mut cfg = ControlFlowGraph::new(blocks);
        find_dominators(&mut cfg);
        find_dominance_frontiers(&mut cfg.blocks);
        cfg.blocks
    }

    fn op(dests: &[Operand], sources: &[Operand]) -> IrNode {
        IrNode::Op(Operation::new(
            Instruction::ADD,
            0,
            dests.to_vec(),
            sources.to_vec(),
        ))
    }

    fn sample(dests: &[Operand], sources: &[Operand]) -> IrNode {
        IrNode::TextureOp(Box::new(TextureOperation::new(
            Instruction::TEXTURE_SAMPLE,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            TextureFlags::empty(),
            0,
            1,
            2,
            dests.to_vec(),
            sources.to_vec(),
        )))
    }

    fn reg(index: i32, reg_type: RegisterType) -> Operand {
        Operand::from_register(Register::new(index, reg_type))
    }

    /// Registers of every type.
    fn registers() -> Vec<Operand> {
        [
            (RegisterType::Gpr, 60),
            (RegisterType::Predicate, 6),
            (RegisterType::Flag, 4),
            (RegisterType::Uniform, 12),
            (RegisterType::UniformPredicate, 4),
            (RegisterType::Shadow, 10),
        ]
        .into_iter()
        .flat_map(|(reg_type, count)| (0..count).map(move |index| reg(index, reg_type)))
        .collect()
    }

    fn operands_mut(node: &mut IrNode) -> Vec<&mut Operand> {
        if let IrNode::Phi(phi) = node {
            return phi.dest.iter_mut().collect();
        }
        node.as_operation_mut().map_or_else(Vec::new, |operation| {
            operation
                .dests
                .iter_mut()
                .chain(&mut operation.sources)
                .collect()
        })
    }

    /// The nodes of each block. Locals are numbered in the order in which they
    /// were allocated, as other tests draw from the same counter.
    fn listing(blocks: &[BasicBlock]) -> Vec<Vec<String>> {
        let mut blocks = blocks.to_vec();
        let mut ids: Vec<i32> = blocks
            .iter_mut()
            .flat_map(|block| &mut block.operations)
            .flat_map(operands_mut)
            .filter(|operand| operand.op_type == OperandType::LocalVariable)
            .map(|operand| operand.value)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let number = |operand: Operand| {
            if operand.op_type != OperandType::LocalVariable {
                return operand;
            }
            // The definition of a phi source is a node of its own.
            let position = ids.binary_search(&operand.value).expect("undefined local");
            Operand::local(position as i32)
        };
        for node in blocks.iter_mut().flat_map(|block| &mut block.operations) {
            for operand in operands_mut(node) {
                *operand = number(*operand);
            }
            if let IrNode::Phi(phi) = node {
                for index in 0..phi.sources_count() {
                    phi.set_source(index, number(*phi.source(index)));
                }
            }
        }
        blocks
            .iter()
            .map(|block| {
                block
                    .operations
                    .iter()
                    .map(|node| format!("{node:?}"))
                    .collect()
            })
            .collect()
    }

    /// Renames `blocks`, after checking that inserting each phi immediately gives
    /// the same.
    fn renamed(mut blocks: Vec<BasicBlock>) -> Vec<BasicBlock> {
        let mut expected = blocks.clone();
        immediate_insertion::rename(&mut expected);
        rename(&mut blocks);
        assert_eq!(listing(&blocks), listing(&expected));
        blocks
    }

    /// The local that holds `register` at the end of a block which writes it with
    /// one operation per register, in the order of `written`.
    fn written_local(block: &BasicBlock, written: &[Operand], register: Operand) -> Operand {
        let first_write = leading_phis(block).count();
        let position = written.iter().position(|&w| w == register).unwrap();
        *block.operations[first_write + position].dest().unwrap()
    }

    #[test]
    fn diamond_in_loop_merges_many_live_registers() {
        let registers = registers();
        // Every sixth register keeps the value from before the loop.
        let is_kept = |index: usize| index % 6 == 5;
        let select = |predicate: &dyn Fn(usize) -> bool| -> Vec<Operand> {
            (0..registers.len())
                .filter(|&index| predicate(index))
                .map(|index| registers[index])
                .collect()
        };
        let written_left = select(&|index| !is_kept(index) && index % 3 != 1);
        let written_right = select(&|index| !is_kept(index) && index % 3 != 0);
        let merged = select(&|index| !is_kept(index));
        assert!(merged.len() >= 64);

        let write_all = |written: &[Operand], value: i32| -> Vec<IrNode> {
            written
                .iter()
                .map(|&register| op(&[register], &[register, Operand::constant(value)]))
                .collect()
        };
        let read_all: Vec<IrNode> = registers
            .chunks(3)
            .map(|registers| op(&[], registers))
            .collect();

        // 0 -> 1 -> (2 | 3) -> 4 -> (1 | 5)
        let blocks = renamed(build(vec![
            (write_all(&registers, 0), Some(1), None),
            (vec![op(&[], &[registers[0]])], Some(2), Some(3)),
            (write_all(&written_left, 1), Some(4), None),
            (write_all(&written_right, 2), Some(4), None),
            (vec![op(&[], &[registers[5]])], Some(5), Some(1)),
            (read_all, None, None),
        ]));

        // The phis are at the start of the two blocks where values meet.
        let phi_counts: Vec<_> = blocks.iter().map(|b| leading_phis(b).count()).collect();
        let merged_count = merged.len();
        assert_eq!(phi_counts, [0, merged_count, 0, 0, merged_count, 0]);
        for (block, phi_count) in blocks.iter().zip(phi_counts) {
            assert!(
                block.operations[phi_count..]
                    .iter()
                    .all(|node| node.as_operation().is_some())
            );
        }

        // Each read after the loop gets the value of its own register.
        let read_locals = blocks[5]
            .operations
            .iter()
            .flat_map(|node| &node.as_operation().unwrap().sources);
        for (index, (&register, &value)) in registers.iter().zip(read_locals).enumerate() {
            let initial = written_local(&blocks[0], &registers, register);
            if is_kept(index) {
                assert_eq!(value, initial);
                continue;
            }

            let phi_of = |block: &BasicBlock, dest: Operand| -> PhiNode {
                leading_phis(block)
                    .find(|phi| phi.dest == Some(dest))
                    .unwrap()
                    .clone()
            };
            let sources = |phi: &PhiNode| -> Vec<(usize, Operand)> {
                (0..phi.sources_count())
                    .map(|index| (phi.block(index), *phi.source(index)))
                    .collect()
            };
            let header = leading_phis(&blocks[1])
                .find(|phi| *phi.source(0) == initial)
                .unwrap();
            assert_eq!(sources(header), [(0, initial), (4, value)]);
            let side = |block_index: usize, written: &[Operand]| {
                if written.contains(&register) {
                    let local = written_local(&blocks[block_index], written, register);
                    (block_index, local)
                } else {
                    (1, header.dest.unwrap())
                }
            };
            assert_eq!(
                sources(&phi_of(&blocks[4], value)),
                [side(2, &written_left), side(3, &written_right)]
            );
        }
    }

    #[test]
    fn deferred_insertion_matches_immediate_insertion_on_random_graphs() {
        let registers = [
            reg(0, RegisterType::Gpr),
            reg(1, RegisterType::Gpr),
            reg(2, RegisterType::Gpr),
            reg(254, RegisterType::Gpr),
            reg(0, RegisterType::Predicate),
            reg(0, RegisterType::Flag),
            reg(3, RegisterType::Uniform),
            reg(1, RegisterType::UniformPredicate),
            reg(70, RegisterType::Shadow),
        ];
        let mut phi_count = 0;
        for seed in 0..2000 {
            let rng = &mut Rng::new(seed);
            let emitted = local();
            let block_count = 1 + rng.below(12);
            let mut contents = Vec::new();
            for index in 0..block_count {
                let mut operations = Vec::new();
                for _ in 0..rng.below(6) {
                    let dests: Vec<_> = (0..rng.below(3)).map(|_| rng.pick(&registers)).collect();
                    let sources: Vec<_> = (0..rng.below(4))
                        .map(|_| match rng.below(8) {
                            0 => Operand::constant(4),
                            1 => Operand::from_cbuf(1, 8),
                            2 => emitted,
                            _ => rng.pick(&registers),
                        })
                        .collect();
                    let node = if rng.below(4) == 0 { sample } else { op };
                    operations.push(node(&dests, &sources));
                }
                let next = Some(index + 1).filter(|&next| next < block_count);
                let branch = (rng.below(2) == 0).then(|| rng.below(block_count));
                contents.push((operations, next, branch));
            }
            // Give the emitted local a definition.
            contents[0].0.insert(0, op(&[emitted], &[]));

            let blocks = renamed(build(contents));
            phi_count += blocks.iter().flat_map(leading_phis).count();
        }
        assert!(phi_count > 5000, "only {phi_count} phis were inserted");
    }

    #[test]
    fn operations_without_registers_are_unchanged() {
        let [first, second] = [local(), local()];
        let comment = IrNode::Comment(CommentNode::new("comment".to_owned()));
        let body = vec![
            op(&[first], &[]),
            op(
                &[second],
                &[Operand::constant(1), Operand::from_cbuf(2, 16)],
            ),
            comment,
            sample(&[], &[first, second]),
            op(&[], &[Operand::undefined(), Operand::label(3), first]),
        ];
        let blocks = build(vec![
            (body.clone(), Some(1), None),
            (vec![], Some(2), Some(1)),
            (body[3..].to_vec(), None, Some(1)),
        ]);
        let before = format!("{blocks:?}");
        assert_eq!(format!("{:?}", renamed(blocks)), before);
    }

    #[test]
    fn registers_are_resolved_between_other_sources() {
        let [written, never_written] = [reg(1, RegisterType::Gpr), reg(2, RegisterType::Gpr)];
        let constant = Operand::constant(7);
        let blocks = renamed(build(vec![
            (vec![op(&[written], &[constant])], Some(1), None),
            (
                vec![
                    op(&[], &[constant, constant]),
                    sample(&[], &[constant, written, constant, never_written, written]),
                ],
                None,
                None,
            ),
        ]));

        let value = *blocks[0].operations[0].dest().unwrap();
        assert_eq!(value.op_type, OperandType::LocalVariable);
        assert_eq!(
            blocks[1].operations[1].as_operation().unwrap().sources,
            [constant, value, constant, Operand::undefined(), value]
        );
    }

    #[test]
    fn phis_are_inserted_after_the_leading_phis() {
        let phi = |id: i32| IrNode::Phi(PhiNode::new(Operand::local(id)));
        let ids = |block: &BasicBlock| -> Vec<i32> {
            block
                .operations
                .iter()
                .map(|node| node.dest().unwrap().value)
                .collect()
        };
        let mut block = BasicBlock::new();
        block.operations = vec![phi(0), phi(1), op(&[Operand::local(2)], &[]), phi(3)];

        insert_phis_into_block(&mut block, Vec::new());
        assert_eq!(ids(&block), [0, 1, 2, 3]);
        insert_phis_into_block(&mut block, vec![phi(4), phi(5)]);
        assert_eq!(ids(&block), [0, 1, 4, 5, 2, 3]);

        let mut block = BasicBlock::new();
        insert_phis_into_block(&mut block, vec![phi(4), phi(5)]);
        assert_eq!(ids(&block), [4, 5]);
    }
}
