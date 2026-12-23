// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SSA (Static Single Assignment) construction.
//!
//! Two-pass algorithm:
//! - Pass 1: Rename register operands within each block to local variables,
//!   then mark phi-function placement via dominance frontiers.
//! - Pass 2: Resolve cross-block register references by walking the
//!   dominator tree and materializing phi nodes on demand.

use std::collections::{HashMap, VecDeque};

use crate::ir::{
    BasicBlock, IrNode, Operand, OperandType, PhiNode, Register, RegisterType, register_consts,
};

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
    map: HashMap<Register, Operand>,
    phi_masks: Vec<u64>,
}

#[allow(clippy::cast_sign_loss)]
impl DefMap {
    fn new(total_keys: usize) -> Self {
        let mask_count = total_keys.div_ceil(64);
        Self {
            map: HashMap::new(),
            phi_masks: vec![0u64; mask_count],
        }
    }

    fn try_add_operand(&mut self, reg: Register, operand: Operand) -> bool {
        if self.map.contains_key(&reg) {
            return false;
        }
        self.map.insert(reg, operand);
        true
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
                let frontiers: Vec<usize> = blocks[df_block].dominance_frontiers.clone();
                for frontier_idx in frontiers {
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
    // node being visited. Here resolution can insert phis at the head of the
    // *current* block (always before its first real operation), shifting the
    // visited operation's index -- track the growth and re-anchor.
    for blk_index in 0..block_count {
        let mut op_index = 0;
        while op_index < blocks[blk_index].operations.len() {
            // Phase 1: collect register sources needing cross-block resolution.
            let mut needs_resolve: Vec<(usize, i32, Register)> = Vec::new();

            if let Some(operation) = blocks[blk_index].operations[op_index].as_operation() {
                for (src_i, &src) in operation.sources.iter().enumerate() {
                    if src.op_type == OperandType::Register {
                        let key = get_key_from_register(src.register());
                        needs_resolve.push((src_i, key, src.register()));
                    }
                }
            }
            // No borrow on `blocks` held beyond this point.

            // Phase 2: resolve each source (may insert phi nodes into blocks,
            // including at the head of this one).
            let len_before = blocks[blk_index].operations.len();
            let mut replacements: Vec<(usize, Operand)> = Vec::with_capacity(needs_resolve.len());
            for (src_i, key, reg) in needs_resolve {
                let resolved = local_defs.get(key).unwrap_or_else(|| {
                    let operand =
                        find_definition_for_curr(&mut global_defs, blocks, blk_index, reg);
                    local_defs.add(key, operand);
                    operand
                });
                replacements.push((src_i, resolved));
            }
            op_index += blocks[blk_index].operations.len() - len_before;

            // Phase 3: apply replacements to the re-anchored operation.
            if let Some(operation) = blocks[blk_index].operations[op_index].as_operation_mut() {
                for (src_i, resolved) in replacements {
                    operation.sources[src_i] = resolved;
                }
            }

            op_index += 1;
        }

        if blk_index < block_count - 1 {
            local_defs.clear();
        }
    }
}

fn find_definition_for_curr(
    global_defs: &mut Vec<DefMap>,
    blocks: &mut [BasicBlock],
    current: usize,
    reg: Register,
) -> Operand {
    if global_defs[current].has_phi(reg) {
        return insert_phi(global_defs, blocks, current, reg);
    }

    if let Some(idom) = blocks[current].immediate_dominator {
        if idom != current {
            return find_definition(global_defs, blocks, idom, reg).local;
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
    global_defs: &mut Vec<DefMap>,
    blocks: &mut [BasicBlock],
    start: usize,
    reg: Register,
) -> Definition {
    match resolve_without_phi(global_defs, blocks, start, reg) {
        Ok(def) => def,
        Err(phi_block) => {
            let local = insert_phi(global_defs, blocks, phi_block, reg);
            Definition {
                block_idx: phi_block,
                local,
            }
        }
    }
}

/// Iteratively materializes the phi node at `root_block_idx` and any transitively
/// required predecessor phi nodes using an explicit heap stack so deeply nested
/// Switch 2 / Ampere uber-shaders (thousands of blocks) never overflow the call stack.
fn insert_phi(
    global_defs: &mut Vec<DefMap>,
    blocks: &mut [BasicBlock],
    root_block_idx: usize,
    reg: Register,
) -> Operand {
    struct PhiFrame {
        block_idx: usize,
        phi: PhiNode,
        preds: Vec<usize>,
        pred_pos: usize,
    }

    let push_frame = |global_defs: &mut Vec<DefMap>,
                      blocks: &[BasicBlock],
                      stack: &mut Vec<PhiFrame>,
                      block_idx: usize|
     -> Operand {
        let local = crate::translation::emitter_context::local();
        // Record in global defs before resolving predecessors (breaks cycles).
        global_defs[block_idx].try_add_operand(reg, local);
        let preds = blocks[block_idx].predecessors.clone();
        stack.push(PhiFrame {
            block_idx,
            phi: PhiNode::new(local),
            preds,
            pred_pos: 0,
        });
        local
    };

    let mut stack: Vec<PhiFrame> = Vec::new();
    let root_local = push_frame(global_defs, blocks, &mut stack, root_block_idx);

    while let Some(frame) = stack.last_mut() {
        if frame.pred_pos < frame.preds.len() {
            let pred = frame.preds[frame.pred_pos];
            match resolve_without_phi(global_defs, blocks, pred, reg) {
                Ok(def) => {
                    frame.phi.add_source(def.block_idx, def.local);
                    frame.pred_pos += 1;
                }
                Err(child_phi_block) => {
                    frame.pred_pos += 1;
                    let child_local = push_frame(global_defs, blocks, &mut stack, child_phi_block);
                    let parent_idx = stack.len() - 2;
                    stack[parent_idx]
                        .phi
                        .add_source(child_phi_block, child_local);
                }
            }
        } else if let Some(done) = stack.pop() {
            add_phi_to_block(&mut blocks[done.block_idx], done.phi);
        }
    }

    root_local
}

/// Inserts a phi node into the block, after any existing phi nodes.
fn add_phi_to_block(block: &mut BasicBlock, phi: PhiNode) {
    // Find the insertion point: after the last existing phi.
    let mut insert_pos = 0;
    for (i, node) in block.operations.iter().enumerate() {
        if matches!(node, IrNode::Phi(_)) {
            insert_pos = i + 1;
        } else {
            break;
        }
    }
    block.operations.insert(insert_pos, IrNode::Phi(phi));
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
